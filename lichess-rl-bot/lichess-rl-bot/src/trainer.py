"""Self-play data generation, replay-buffer training loop, arena gating and checkpoint promotion.

Process layout (``python main.py train``)::

    trainer process ──spawns──> N self-play workers  (CPU, read models/best.pt, write data/replay/selfplay_*.npz)
         │                                   ▲
         │ reads selfplay_* + live_* shards  │ hot-reload best.pt when it changes
         ▼                                   │
    train steps ──> latest.pt ──arena vs best──> promote ──> best.pt <── Lichess bot (also writes live_* shards)

Everything is exchanged through atomically written files, so workers, trainer and bot can start/stop freely.
"""
from __future__ import annotations

import copy
import logging
import multiprocessing as mp
import os
import signal
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import chess
import numpy as np
import torch
import torch.nn.functional as F
from filelock import FileLock, Timeout

from .board_encoder import POLICY_SIZE, encode_board, material_balance, planes_to_float
from .checkpoint import CheckpointManager
from .config import Config, MCTSCfg, SelfPlayCfg, load_config
from .mcts import MCTS, Evaluator
from .model import NNEvaluator, build_model, count_parameters, model_cfg_from_dict, resolve_device
from .replay import TOP_K, GameRecorder, ReplayBuffer, ReplayStore
from .utils import set_seed, setup_logging

log = logging.getLogger(__name__)


# =============================================================================== games
def adjudicate(board: chess.Board, threshold: float) -> float:
    """White-perspective result for an unfinished game, decided by material (clear edge => win, else draw)."""
    bal = material_balance(board, chess.WHITE)
    return 1.0 if bal >= threshold else -1.0 if bal <= -threshold else 0.0


def game_result(board: chess.Board) -> Optional[float]:
    """White-perspective result if the game is over (claimable draws count), else None."""
    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        return None
    return 0.0 if outcome.winner is None else (1.0 if outcome.winner == chess.WHITE else -1.0)


def play_selfplay_game(
    evaluator: Evaluator,
    mcts_cfg: MCTSCfg,
    sp_cfg: SelfPlayCfg,
    rng: np.random.Generator,
    simulations: Optional[int] = None,
    value_mix: float = 0.0,
    stop: Optional[threading.Event | Any] = None,
) -> Tuple[Optional[Dict[str, np.ndarray]], Dict[str, Any]]:
    """Play one self-play game. Returns (shard or None, stats). Policy targets = root visit distributions."""
    board = chess.Board()
    mcts = MCTS(evaluator, mcts_cfg, rng)
    rec = GameRecorder()
    t0 = time.perf_counter()
    result: Optional[float] = None
    reason = "unknown"
    while True:
        result = game_result(board)
        if result is not None:
            reason = "terminal"
            break
        if board.ply() >= sp_cfg.max_plies:
            result = adjudicate(board, sp_cfg.adjudicate_threshold) if sp_cfg.adjudicate_material else 0.0
            reason = "max_plies"
            break
        if stop is not None and stop.is_set():
            return None, {"aborted": True}
        res = mcts.search(board, num_simulations=simulations or sp_cfg.simulations, add_noise=True)
        idx, val = res.policy_target(TOP_K)
        rec.add(encode_board(board), idx, val, board.turn, res.root_value)
        temp = sp_cfg.temperature if board.ply() < sp_cfg.temperature_plies else 0.0
        board.push(res.sample_move(temp, rng))
    stats = {"plies": board.ply(), "result": result, "reason": reason, "seconds": time.perf_counter() - t0}
    return rec.finalize(result, value_mix), stats


def run_match(eval_a: Evaluator, eval_b: Evaluator, games: int, simulations: int, mcts_cfg: MCTSCfg,
              max_plies: int, adjudicate_threshold: float, rng: np.random.Generator,
              stop: Optional[Any] = None) -> Optional[Tuple[float, int, int, int]]:
    """A vs B, colours alternate. Returns (score_a, wins_a, draws, losses_a) or None if stopped early."""
    wins = draws = losses = 0
    for g in range(games):
        a_white = g % 2 == 0
        players = {chess.WHITE: MCTS(eval_a if a_white else eval_b, mcts_cfg, rng),
                   chess.BLACK: MCTS(eval_b if a_white else eval_a, mcts_cfg, rng)}
        board = chess.Board()
        while True:
            res = game_result(board)
            if res is not None:
                break
            if board.ply() >= max_plies:
                res = adjudicate(board, adjudicate_threshold)
                break
            if stop is not None and stop.is_set():
                return None
            sr = players[board.turn].search(board, num_simulations=simulations)
            board.push(sr.sample_move(1.0 if board.ply() < 8 else 0.0, rng))  # a little opening variety
        a_result = res if a_white else -res
        wins += a_result > 0
        losses += a_result < 0
        draws += a_result == 0
    return (wins + 0.5 * draws) / max(games, 1), wins, draws, losses


def play_vs_random(evaluator: Evaluator, games: int, simulations: int, mcts_cfg: MCTSCfg, seed: int = 0,
                   max_plies: int = 200) -> Tuple[float, int, int, int]:
    """Sanity check: the network (with MCTS) against a uniformly random mover."""
    rng = np.random.default_rng(seed)
    wins = draws = losses = 0
    for g in range(games):
        net_white = g % 2 == 0
        mcts = MCTS(evaluator, mcts_cfg, rng)
        board = chess.Board()
        while True:
            res = game_result(board)
            if res is not None:
                break
            if board.ply() >= max_plies:
                res = adjudicate(board, 3.0)
                break
            if board.turn == (chess.WHITE if net_white else chess.BLACK):
                move = mcts.search(board, num_simulations=simulations).best_move()
            else:
                move = list(board.legal_moves)[int(rng.integers(board.legal_moves.count()))]
            board.push(move)
        r = res if net_white else -res
        wins += r > 0
        losses += r < 0
        draws += r == 0
    return (wins + 0.5 * draws) / max(games, 1), wins, draws, losses


# =============================================================================== self-play worker
def selfplay_worker(worker_id: int, cfg: Config, stop_event) -> None:
    """Runs forever (until ``stop_event``): play games with the current best model and store them."""
    setup_logging(f"selfplay-{worker_id}", cfg.logs_dir)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the parent coordinates shutdown through stop_event
    signal.signal(signal.SIGTERM, lambda *_: stop_event.set())
    torch.set_num_threads(cfg.selfplay.torch_threads)
    if cfg.selfplay.nice and hasattr(os, "nice"):
        try:
            os.nice(cfg.selfplay.nice)
        except OSError:
            pass
    rng = np.random.default_rng(cfg.seed + 1000 * (worker_id + 1) + os.getpid())
    ckpt = CheckpointManager(cfg.models_dir)
    ckpt.ensure_initial_best(cfg.model)
    evaluator = ckpt.load_best_evaluator(cfg.selfplay.device)
    store = ReplayStore(cfg.data_dir)
    parent = mp.parent_process()
    log.info("Self-play worker %d started (model v%d)", worker_id, evaluator.version)
    games = 0
    while not stop_event.is_set():
        if parent is not None and not parent.is_alive():
            break
        ckpt.refresh_evaluator(evaluator)
        try:
            shard, stats = play_selfplay_game(evaluator, cfg.mcts, cfg.selfplay, rng, stop=stop_event)
        except Exception:
            log.exception("Self-play game failed; retrying")
            time.sleep(2.0)
            continue
        if shard is None:
            continue
        store.save("selfplay", shard)
        games += 1
        log.info("game %d: %s plies=%d result=%+.0f (%s) %.1fs v%d", games, "W" if stats["result"] > 0 else "B" if stats["result"] < 0 else "D",
                 stats["plies"], stats["result"], stats["reason"], stats["seconds"], evaluator.version)
    log.info("Self-play worker %d stopped after %d games", worker_id, games)


# =============================================================================== training
def lr_at(step: int, cfg) -> float:
    return cfg.lr * (cfg.lr_gamma ** sum(step >= m for m in cfg.lr_milestones))


def make_targets(batch: Dict[str, np.ndarray], device: torch.device) -> Tuple[torch.Tensor, ...]:
    x = torch.from_numpy(planes_to_float(batch["planes"])).to(device)
    idx = torch.from_numpy(batch["pol_idx"].astype(np.int64)).to(device)
    val = torch.from_numpy(batch["pol_val"].astype(np.float32)).to(device)
    pi = torch.zeros(x.shape[0], POLICY_SIZE, device=device).scatter_add_(1, idx, val)
    pi = pi / pi.sum(1, keepdim=True).clamp_min(1e-8)
    z = torch.from_numpy(batch["z"]).to(device)
    wdl = torch.stack([z.clamp(min=0), 1.0 - z.abs(), (-z).clamp(min=0)], dim=1)  # soft (win, draw, loss)
    mask = torch.from_numpy(batch["has_pol"].astype(np.float32)).to(device)
    return x, pi, wdl, mask


def train_step(model: torch.nn.Module, optimizer: torch.optim.Optimizer, batch: Dict[str, np.ndarray],
               device: torch.device, value_weight: float = 1.0, grad_clip: float = 5.0) -> Dict[str, float]:
    model.train()
    x, pi, wdl, mask = make_targets(batch, device)
    logits, wdl_logits = model(x)
    p_per = -(pi * F.log_softmax(logits, dim=1)).sum(1)
    p_loss = (p_per * mask).sum() / mask.sum().clamp_min(1.0)
    v_loss = -(wdl * F.log_softmax(wdl_logits, dim=1)).sum(1).mean()
    loss = p_loss + value_weight * v_loss
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    if grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    with torch.no_grad():
        agree = ((logits.argmax(1) == pi.argmax(1)).float() * mask).sum() / mask.sum().clamp_min(1.0)
    return {"loss": loss.item(), "policy": p_loss.item(), "value": v_loss.item(), "top1": agree.item()}


class Trainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = resolve_device(cfg.train.device)
        self.ckpt = CheckpointManager(cfg.models_dir, keep=cfg.train.keep_checkpoints)
        self.rng = np.random.default_rng(cfg.seed)
        self.model_cfg = cfg.model
        self.step = 0
        self.cycle = 0

        latest, best = self.ckpt.load_latest(), self.ckpt.load_best()
        if best is None:
            self.ckpt.ensure_initial_best(cfg.model)
            best = self.ckpt.load_best()
        source = latest or best
        assert source is not None
        self.model_cfg = model_cfg_from_dict(source["model_cfg"])
        if asdict(self.model_cfg) != asdict(cfg.model):
            log.warning("Checkpoint architecture %s differs from config.yaml %s - keeping the checkpoint's.",
                        asdict(self.model_cfg), asdict(cfg.model))
        self.model = build_model(self.model_cfg).to(self.device)
        self.model.load_state_dict(source["model"])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
        if latest is not None:
            self.step, self.cycle = int(latest.get("step", 0)), int(latest.get("cycle", 0))
            try:
                self.optimizer.load_state_dict(latest["optimizer"])
            except Exception as exc:
                log.warning("Could not restore optimizer state (%s) - starting a fresh optimizer", exc)
        self.best_version = int(best.get("version", 0)) if best else 0
        log.info("Trainer ready: %d parameters, device=%s, step=%d, best version=%d",
                 count_parameters(self.model), self.device, self.step, self.best_version)

        self.store = ReplayStore(cfg.data_dir)
        self.buffer = ReplayBuffer(self.store, cfg.train.buffer_selfplay, cfg.train.buffer_live,
                                   cfg.train.delete_evicted_selfplay)
        self.sample_credit = 0.0  # how many samples we may still draw (bounded by new data * max_sample_reuse)

    # ------------------------------------------------------------------ one training cycle
    def train_cycle(self, steps: int) -> Dict[str, float]:
        tcfg = self.cfg.train
        acc: Dict[str, float] = {}
        for _ in range(steps):
            for g in self.optimizer.param_groups:
                g["lr"] = lr_at(self.step, tcfg)
            batch = self.buffer.sample(tcfg.batch_size, tcfg.live_fraction, self.rng)
            m = train_step(self.model, self.optimizer, batch, self.device, tcfg.value_loss_weight, tcfg.grad_clip)
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            self.step += 1
            self.sample_credit -= tcfg.batch_size
            if self.step % tcfg.checkpoint_every_steps == 0:
                self.ckpt.save_periodic(self.model, self.model_cfg, self.step, self.best_version)
        return {k: v / max(steps, 1) for k, v in acc.items()}

    # ------------------------------------------------------------------ arena / promotion
    def maybe_promote(self, stop_event) -> None:
        acfg = self.cfg.arena
        if acfg.games <= 0:
            self.promote(None)
            return
        best_ckpt = self.ckpt.load_best()
        if best_ckpt is None:
            self.promote(None)
            return
        arena_dev = self.device
        cand = NNEvaluator.from_model(self.model, self.model_cfg, arena_dev)
        incumbent = NNEvaluator.from_checkpoint(best_ckpt, arena_dev)
        t0 = time.time()
        out = run_match(cand, incumbent, acfg.games, acfg.simulations, self.cfg.mcts, acfg.max_plies,
                        self.cfg.selfplay.adjudicate_threshold, self.rng, stop=stop_event)
        if out is None:
            return
        score, w, d, l = out
        log.info("Arena: candidate vs best v%d  +%d =%d -%d  score=%.3f (need %.2f) in %.0fs",
                 incumbent.version, w, d, l, score, acfg.promote_threshold, time.time() - t0)
        if score >= acfg.promote_threshold:
            self.promote(score)

    def promote(self, score: Optional[float]) -> None:
        self.best_version += 1
        self.ckpt.save_best(self.model, self.model_cfg, self.best_version, self.step, score)

    # ------------------------------------------------------------------ main loop
    def run(self, stop_event) -> None:
        tcfg, acfg = self.cfg.train, self.cfg.arena
        last_report = 0.0
        while not stop_event.is_set():
            added = self.buffer.refresh()
            self.sample_credit += added * tcfg.max_sample_reuse
            size = len(self.buffer)
            if size < tcfg.min_buffer:
                if time.time() - last_report > 30:
                    log.info("Waiting for data: %d / %d positions %s", size, tcfg.min_buffer, self.buffer.sizes())
                    last_report = time.time()
                stop_event.wait(tcfg.idle_sleep_s)
                continue
            steps = min(tcfg.steps_per_cycle, int(self.sample_credit // tcfg.batch_size))
            if steps <= 0:
                stop_event.wait(tcfg.idle_sleep_s)  # trained enough on the current data: wait for more games
                continue
            t0 = time.time()
            m = self.train_cycle(steps)
            self.cycle += 1
            self.ckpt.save_latest(self.model, self.model_cfg, self.optimizer, self.step, self.cycle, self.best_version)
            log.info("cycle %d step %d | loss %.3f (policy %.3f value %.3f top1 %.2f) | buffer %s | lr %.2e | %.1fs",
                     self.cycle, self.step, m["loss"], m["policy"], m["value"], m["top1"], self.buffer.sizes(),
                     lr_at(self.step, tcfg), time.time() - t0)
            if self.cycle % max(acfg.every_cycles, 1) == 0 and not stop_event.is_set():
                self.maybe_promote(stop_event)
        self.ckpt.save_latest(self.model, self.model_cfg, self.optimizer, self.step, self.cycle, self.best_version)
        log.info("Trainer stopped at step %d (final checkpoint saved)", self.step)


# =============================================================================== entry points
def start_selfplay_workers(cfg: Config, n: int):
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    procs = [ctx.Process(target=selfplay_worker, args=(i, cfg, stop), name=f"selfplay-{i}", daemon=True) for i in range(n)]
    for p in procs:
        p.start()
    return stop, procs


def _install_signal_handlers(stop_event: threading.Event, worker_stop) -> None:
    def handler(signum, _frame):
        log.info("Signal %s received - shutting down gracefully", signum)
        stop_event.set()
        if worker_stop is not None:
            worker_stop.set()

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)


def _stop_workers(worker_stop, procs) -> None:
    if worker_stop is not None:
        worker_stop.set()
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()


def main_train(cfg: Config, with_training: bool = True) -> None:
    """``train``: self-play workers + training loop. ``selfplay``: workers only (e.g. extra machines)."""
    setup_logging("trainer" if with_training else "selfplay", cfg.logs_dir)
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.train.torch_threads)
    lock = FileLock(str(cfg.models_dir / ".trainer.lock"), timeout=0)
    if with_training:
        try:
            lock.acquire()
        except Timeout:
            raise SystemExit("Another trainer is already running on this models/ directory.")
    CheckpointManager(cfg.models_dir).ensure_initial_best(cfg.model)
    worker_stop, procs = (None, [])
    if cfg.selfplay.workers > 0:
        worker_stop, procs = start_selfplay_workers(cfg, cfg.selfplay.workers)
        log.info("Started %d self-play worker(s)", len(procs))
    stop = threading.Event()
    _install_signal_handlers(stop, worker_stop)
    try:
        if with_training:
            Trainer(cfg).run(stop)
        else:
            while not stop.is_set() and any(p.is_alive() for p in procs):
                stop.wait(5.0)
    finally:
        _stop_workers(worker_stop, procs)
        if with_training:
            lock.release()


if __name__ == "__main__":  # pragma: no cover
    main_train(load_config())
