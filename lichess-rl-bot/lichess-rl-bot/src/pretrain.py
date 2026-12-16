"""Pre-training so the bot does not start from random play.

Two data sources (both end by writing ``models/best.pt`` + ``models/latest.pt``):

``heuristic``  Zero downloads. Plays games with MCTS driven by a material evaluator (uniform priors), turning
               the visit distributions + blended outcomes into training targets. Teaches the network material
               and basic tactics (do not hang pieces, take free pieces, deliver simple mates).
``pgn``        Supervised imitation of strong human games (Lichess database ``.pgn``, ``.pgn.zst``, ``.pgn.bz2``,
               ``.pgn.gz`` or ``.zip``). Policy = move played, value = game result. Gives the most natural play.

Both can be combined: run ``pgn`` (or ``heuristic``) first, then let ``train`` improve the network by self-play.
"""
from __future__ import annotations

import bz2
import gzip
import io
import logging
import math
import multiprocessing as mp
import time
import zipfile
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import chess
import chess.pgn
import numpy as np
import torch

from .board_encoder import encode_board, move_to_index, unpack_planes
from .checkpoint import CheckpointManager
from .config import Config
from .mcts import MaterialEvaluator
from .model import build_model, count_parameters, resolve_device
from .replay import KEYS, TOP_K, GameRecorder, Shard
from .trainer import play_selfplay_game, play_vs_random, train_step
from .utils import set_seed

log = logging.getLogger(__name__)


# =============================================================================== heuristic bootstrap
def _heuristic_game(args) -> Optional[Shard]:
    seed, cfg = args
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    sp = cfg.selfplay
    sp = type(sp)(**{**sp.__dict__, "max_plies": cfg.pretrain.max_plies, "temperature_plies": 30})
    shard, _ = play_selfplay_game(MaterialEvaluator(), cfg.mcts, sp, rng, simulations=cfg.pretrain.simulations,
                                  value_mix=cfg.pretrain.value_mix)
    return shard


def generate_heuristic_data(cfg: Config, games: int, workers: int) -> Shard:
    ctx = mp.get_context("spawn")
    shards: List[Shard] = []
    t0 = time.time()
    jobs = [(cfg.seed * 7919 + i, cfg) for i in range(games)]
    with ctx.Pool(max(workers, 1)) as pool:
        for i, shard in enumerate(pool.imap_unordered(_heuristic_game, jobs), 1):
            if shard is not None:
                shards.append(shard)
            if i % 10 == 0 or i == games:
                n = sum(len(s["z"]) for s in shards)
                log.info("heuristic games %d/%d  positions=%d  (%.0fs)", i, games, n, time.time() - t0)
    return {k: np.concatenate([s[k] for s in shards]) for k in KEYS}


# =============================================================================== PGN imitation
def open_pgn(path: str | Path) -> io.TextIOBase:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".zst":
        import zstandard

        return io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(open(path, "rb")), encoding="utf-8", errors="replace")
    if suffix == ".bz2":
        return io.TextIOWrapper(bz2.open(path, "rb"), encoding="utf-8", errors="replace")
    if suffix == ".gz":
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding="utf-8", errors="replace")
    if suffix == ".zip":
        zf = zipfile.ZipFile(path)
        name = next(n for n in zf.namelist() if n.lower().endswith(".pgn"))
        return io.TextIOWrapper(zf.open(name), encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


_RESULTS = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}


def _game_ok(game: chess.pgn.Game, min_elo: int) -> Optional[float]:
    h = game.headers
    if h.get("Variant", "Standard") not in ("Standard", "?"):
        return None
    if h.get("Termination", "Normal") in ("Abandoned", "Rules infraction", "Unterminated"):
        return None
    result = _RESULTS.get(h.get("Result", "*"))
    if result is None:
        return None
    try:
        if min(int(h["WhiteElo"]), int(h["BlackElo"])) < min_elo:
            return None
    except (KeyError, ValueError):
        return None
    return result


def generate_pgn_data(path: str | Path, min_elo: int, max_positions: int, max_games: int) -> Shard:
    shards: List[Shard] = []
    n_games = n_pos = 0
    t0 = time.time()
    with open_pgn(path) as fh:
        while n_pos < max_positions and n_games < max_games:
            try:
                game = chess.pgn.read_game(fh)
            except Exception as exc:
                log.warning("PGN parse error, skipping game: %s", exc)
                continue
            if game is None:
                break
            result = _game_ok(game, min_elo)
            if result is None:
                continue
            board = game.board()
            rec = GameRecorder()
            for move in game.mainline_moves():  # the parser already guarantees legality
                idx = np.zeros(TOP_K, dtype=np.int16)
                val = np.zeros(TOP_K, dtype=np.float16)
                idx[0] = move_to_index(move, board.turn == chess.BLACK)
                val[0] = 1.0
                rec.add(encode_board(board), idx, val, board.turn)
                board.push(move)
            if len(rec) < 10:
                continue
            shard = rec.finalize(result)  # z = game result from each position's side-to-move view
            assert shard is not None
            shards.append(shard)
            n_games += 1
            n_pos += len(rec)
            if n_games % 500 == 0:
                log.info("PGN: %d games, %d positions (%.0fs)", n_games, n_pos, time.time() - t0)
    if not shards:
        raise SystemExit(f"No usable games found in {path} (min_elo={min_elo}). Lower --min-elo or check the file.")
    log.info("PGN: using %d games / %d positions", n_games, n_pos)
    return {k: np.concatenate([s[k] for s in shards]) for k in KEYS}


# =============================================================================== supervised training
def fit(cfg: Config, data: Shard, epochs: int, device: torch.device, tag: str):
    pc = cfg.pretrain
    model = build_model(cfg.model).to(device)
    log.info("%s: training %d-parameter network on %d positions for %d epochs", tag, count_parameters(model), len(data["z"]), epochs)
    opt = torch.optim.AdamW(model.parameters(), lr=pc.lr, weight_decay=pc.weight_decay)
    n = len(data["z"])
    steps_per_epoch = max(1, math.ceil(n / pc.batch_size))
    total = steps_per_epoch * epochs
    rng = np.random.default_rng(cfg.seed)
    step, t0 = 0, time.time()
    for epoch in range(epochs):
        order = rng.permutation(n)
        acc: Dict[str, float] = {}
        for b in range(steps_per_epoch):
            idx = order[b * pc.batch_size:(b + 1) * pc.batch_size]
            batch = {k: data[k][idx] for k in KEYS}
            batch["planes"] = unpack_planes(batch["planes"])
            lr = pc.lr * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * step / total)))  # cosine decay
            for g in opt.param_groups:
                g["lr"] = lr
            m = train_step(model, opt, batch, device, cfg.train.value_loss_weight, cfg.train.grad_clip)
            for k, v in m.items():
                acc[k] = acc.get(k, 0.0) + v
            step += 1
        log.info("%s epoch %d/%d | loss %.3f policy %.3f value %.3f top1 %.2f | %.0fs", tag, epoch + 1, epochs,
                 *(acc[k] / steps_per_epoch for k in ("loss", "policy", "value", "top1")), time.time() - t0)
    return model, opt, step


def run_pretrain(cfg: Config, mode: str, pgn: Optional[str] = None, games: Optional[int] = None,
                 epochs: Optional[int] = None, workers: Optional[int] = None, min_elo: Optional[int] = None,
                 max_positions: Optional[int] = None, force: bool = False) -> None:
    pc = cfg.pretrain
    set_seed(cfg.seed)
    ckpt = CheckpointManager(cfg.models_dir, keep=cfg.train.keep_checkpoints)
    if ckpt.best_path.exists() and not force:
        v = (ckpt.load_best() or {}).get("version", "?")
        raise SystemExit(f"{ckpt.best_path} already exists (version {v}). Re-run with --force to overwrite it.")
    torch.set_num_threads(cfg.train.torch_threads)
    device = resolve_device(cfg.train.device)

    if mode == "heuristic":
        data = generate_heuristic_data(cfg, games or pc.games, workers or pc.workers)
    elif mode == "pgn":
        if not pgn:
            raise SystemExit("--pgn FILE is required in pgn mode")
        data = generate_pgn_data(pgn, min_elo or pc.min_elo, max_positions or pc.max_positions, pc.max_games)
    else:
        raise SystemExit(f"Unknown pretrain mode {mode!r}")

    model, opt, step = fit(cfg, data, epochs or pc.epochs, device, mode)
    ckpt.save_best(model, cfg.model, version=1, step=0, score=None)
    ckpt.save_latest(model, cfg.model, opt, step=0, cycle=0, version=1)
    log.info("Pretraining finished -> %s (version 1)", ckpt.best_path)

    # quick strength sanity check against a uniformly random mover
    model.eval()
    from .model import NNEvaluator

    ev = NNEvaluator.from_model(model.cpu(), cfg.model, "cpu")
    score, w, d, l = play_vs_random(ev, games=4, simulations=48, mcts_cfg=cfg.mcts, seed=cfg.seed)
    log.info("Sanity check vs random mover (4 games, 48 sims): +%d =%d -%d (score %.2f)", w, d, l, score)
