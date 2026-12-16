"""Lichess Bot API client (berserk).

* One thread streams account events (challenges / game starts); each game runs in its own ``GameSession`` thread.
* All games share one thread-safe ``NNEvaluator`` that hot-reloads ``models/best.pt`` when the trainer promotes a
  new model; each game owns its own MCTS tree.
* Every finished game is written to the replay directory (``live_*.npz``: our MCTS policies + the real result) and
  appended to ``data/pgn/live_games.pgn`` -> the trainer mixes these into its batches (``train.live_fraction``).
* Disconnects (event stream or game stream) are retried with exponential back-off; HTTP 429 sleeps for a minute.
"""
from __future__ import annotations

import datetime as dt
import logging
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import berserk
import chess
import chess.pgn
import numpy as np
import requests
from berserk.exceptions import ApiError, ResponseError

from .board_encoder import encode_board
from .checkpoint import CheckpointManager
from .config import Config, LichessCfg, load_config
from .mcts import MCTS
from .model import NNEvaluator
from .replay import TOP_K, GameRecorder, ReplayStore
from .utils import set_seed, setup_logging

log = logging.getLogger(__name__)

NETWORK_ERRORS = (requests.exceptions.RequestException, ConnectionError, TimeoutError, OSError)


# =============================================================================== helpers
def to_seconds(value: Any, default: float = 0.0) -> float:
    """berserk converts top-level clock fields to ``timedelta`` but the nested ``gameFull.state`` stays in ms."""
    if value is None:
        return default
    if isinstance(value, dt.timedelta):
        return value.total_seconds()
    if isinstance(value, dt.datetime):  # defensive: never expected
        return default
    return float(value) / 1000.0


def allocate_time(time_left_s: float, increment_s: float, fullmove: int, cfg: LichessCfg) -> float:
    """Seconds to think about the next move. Never plans to use more than what is left minus a lag margin."""
    overhead = cfg.move_overhead_ms / 1000.0
    usable = max(time_left_s - overhead, 0.0)
    moves_to_go = max(cfg.min_moves_to_go, cfg.expected_game_moves - fullmove)
    budget = usable / moves_to_go + cfg.increment_use * increment_s
    budget = min(budget, usable * cfg.max_fraction_of_remaining + cfg.increment_use * increment_s)
    budget = min(budget, cfg.max_move_time_s)
    budget = max(budget, cfg.min_move_time_s)
    return min(budget, max(usable - 0.05, 0.02))


@dataclass
class Decision:
    accept: bool
    decline_reason: str = "generic"
    note: str = ""


class ChallengePolicy:
    def __init__(self, cfg: LichessCfg, my_id: str):
        self.cfg = cfg
        self.my_id = my_id.lower()

    def evaluate(self, ch: Dict[str, Any], busy_slots: int) -> Decision:
        c = self.cfg
        challenger = ch.get("challenger") or {}
        cid = str(challenger.get("id", "")).lower()
        if cid == self.my_id:
            return Decision(False, note="own challenge")
        if cid in {u.lower() for u in c.blacklist}:
            return Decision(False, "generic", "blacklisted")
        if c.whitelist and cid not in {u.lower() for u in c.whitelist}:
            return Decision(False, "generic", "not whitelisted")
        is_bot = challenger.get("title") == "BOT"
        if is_bot and not c.accept_bots:
            return Decision(False, "noBot", "bots not accepted")
        if not is_bot and not c.accept_humans:
            return Decision(False, "onlyBot", "humans not accepted")
        if (ch.get("variant") or {}).get("key", "standard") not in c.allowed_variants:
            return Decision(False, "standard", "variant")
        if ch.get("rated") and not c.accept_rated:
            return Decision(False, "casual", "rated")
        if not ch.get("rated") and not c.accept_casual:
            return Decision(False, "rated", "casual")
        tc = ch.get("timeControl") or {}
        if tc.get("type") != "clock":
            return Decision(False, "timeControl", "no clock")
        if ch.get("speed") not in c.allowed_speeds:
            return Decision(False, "timeControl", f"speed {ch.get('speed')}")
        limit, inc = int(tc.get("limit", 0)), int(tc.get("increment", 0))
        if not (c.min_initial_seconds <= limit <= c.max_initial_seconds):
            return Decision(False, "tooFast" if limit < c.min_initial_seconds else "tooSlow", f"initial {limit}s")
        if not (c.min_increment_seconds <= inc <= c.max_increment_seconds):
            return Decision(False, "tooFast" if inc < c.min_increment_seconds else "tooSlow", f"increment {inc}s")
        if busy_slots >= c.max_concurrent_games:
            return Decision(False, "later", "busy")
        return Decision(True)


# =============================================================================== one game
class GameSession:
    def __init__(self, bot: "LichessBot", game_id: str):
        self.bot = bot
        self.client = bot.client
        self.cfg = bot.cfg.lichess
        self.game_id = game_id
        self.mcts = MCTS(bot.evaluator, bot.cfg.mcts, np.random.default_rng())
        self.my_color: Optional[chess.Color] = None
        self.initial_fen = "startpos"
        self.white: Dict[str, Any] = {}
        self.black: Dict[str, Any] = {}
        self.rated = False
        self.finished = False
        self.search_log: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # moves played so far -> (policy idx, val)
        self._acted_at_len = -1
        self._greeted = False

    # ---------------------------------------------------------------- thread entry
    def run(self) -> None:
        threading.current_thread().name = f"game-{self.game_id}"
        failures, backoff = 0, 1.0
        try:
            while not self.finished and not self.bot.stop_event.is_set():
                try:
                    for event in self.client.bots.stream_game_state(self.game_id):
                        failures, backoff = 0, 1.0
                        self._handle_event(event)
                        if self.finished or self.bot.stop_event.is_set():
                            break
                except ResponseError as exc:
                    if exc.status_code == 404:
                        log.warning("Game %s not found - giving up", self.game_id)
                        return
                    failures += 1
                    wait = 60.0 if exc.status_code == 429 else backoff
                    log.warning("Game %s stream error %s - retry in %.0fs", self.game_id, exc.status_code, wait)
                    time.sleep(wait)
                    backoff = min(backoff * 2, 30.0)
                except NETWORK_ERRORS as exc:
                    failures += 1
                    log.warning("Game %s connection problem (%s) - retry in %.0fs", self.game_id, exc, backoff)
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 30.0)
                else:
                    if not self.finished:  # stream closed silently -> reconnect (gameFull re-syncs everything)
                        failures += 1
                        time.sleep(min(backoff, 5.0))
                if failures > 30:
                    log.error("Game %s: too many failures - giving up", self.game_id)
                    return
        except Exception:
            log.exception("Game %s crashed", self.game_id)
        finally:
            self.bot.game_ended(self.game_id)

    # ---------------------------------------------------------------- events
    def _handle_event(self, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "gameFull":
            self._on_full(event)
            self._on_state(event["state"])
        elif kind == "gameState":
            self._on_state(event)
        elif kind == "opponentGone":
            log.info("Game %s: opponent gone (%s)", self.game_id, event.get("gone"))

    def _on_full(self, ev: Dict[str, Any]) -> None:
        self.white, self.black = ev.get("white") or {}, ev.get("black") or {}
        self.initial_fen = ev.get("initialFen", "startpos")
        self.rated = bool(ev.get("rated"))
        self.my_color = chess.WHITE if str(self.white.get("id", "")).lower() == self.bot.my_id else chess.BLACK
        opp = self.black if self.my_color == chess.WHITE else self.white
        variant = (ev.get("variant") or {}).get("key", "standard")
        if variant != "standard":
            log.warning("Game %s has unsupported variant %s - resigning", self.game_id, variant)
            self._safe(lambda: self.client.bots.resign_game(self.game_id))
            return
        if not self._greeted:
            self._greeted = True
            log.info("Game %s started: %s vs %s (%s, %s)", self.game_id, "white" if self.my_color else "black",
                     opp.get("name", opp.get("id", "?")), "rated" if self.rated else "casual", ev.get("speed"))
            if self.cfg.greeting:
                self._safe(lambda: self.client.bots.post_message(self.game_id, self.cfg.greeting))

    def _build_board(self, moves: List[str]) -> chess.Board:
        board = chess.Board() if self.initial_fen in (None, "startpos") else chess.Board(self.initial_fen)
        for uci in moves:
            board.push_uci(uci)
        return board

    def _on_state(self, state: Dict[str, Any]) -> None:
        if self.my_color is None:
            return
        status = state.get("status", "started")
        moves = (state.get("moves") or "").split()
        if status not in ("created", "started"):
            self._finish(state, moves)
            return
        board = self._build_board(moves)
        if board.is_game_over() or board.turn != self.my_color or len(moves) == self._acted_at_len:
            return
        self._acted_at_len = len(moves)
        t0 = time.perf_counter()
        try:
            move = self._choose_move(board, state)
        except Exception:
            log.exception("Search failed in game %s - falling back to a random legal move", self.game_id)
            move = random.choice(list(board.legal_moves))
        self._send_move(move, time.perf_counter() - t0)

    # ---------------------------------------------------------------- thinking
    def _choose_move(self, board: chess.Board, state: Dict[str, Any]) -> chess.Move:
        self.bot.reload_model_if_due()
        white = self.my_color == chess.WHITE
        left = to_seconds(state.get("wtime" if white else "btime"), default=60.0)
        inc = to_seconds(state.get("winc" if white else "binc"), default=0.0)
        budget = allocate_time(left, inc, board.fullmove_number, self.cfg)
        res = self.mcts.search(board, num_simulations=self.cfg.max_simulations, time_limit=budget,
                               reuse_tree=self.cfg.reuse_tree, should_stop=self.bot.stop_event.is_set)
        temp = self.cfg.opening_temperature if board.ply() < self.cfg.opening_temperature_plies else 0.0
        move = res.sample_move(temp, self.mcts.rng)
        idx, val = res.policy_target(TOP_K)
        self.search_log[len(board.move_stack)] = (idx, val)
        log.info("Game %s ply %d: %s | %d sims %.2fs (budget %.2fs, clock %.1fs) | value %+.2f | %d nps", self.game_id,
                 board.ply(), board.san(move), res.simulations, res.elapsed, budget, left, res.root_value,
                 res.simulations / max(res.elapsed, 1e-6))
        return move

    def _send_move(self, move: chess.Move, think_s: float) -> None:
        for attempt in range(4):
            try:
                self.client.bots.make_move(self.game_id, move.uci())
                return
            except ResponseError as exc:
                if exc.status_code in (400, 404):  # illegal / game already over: nothing to retry
                    log.warning("Game %s: move %s rejected (%s)", self.game_id, move.uci(), exc)
                    return
                time.sleep(60.0 if exc.status_code == 429 else 0.3 * (attempt + 1))
            except NETWORK_ERRORS:
                time.sleep(0.3 * (attempt + 1))
        log.error("Game %s: could not send move %s", self.game_id, move.uci())

    # ---------------------------------------------------------------- end of game / learning
    def _finish(self, state: Dict[str, Any], moves: List[str]) -> None:
        if self.finished:
            return
        self.finished = True
        status, winner = state.get("status"), state.get("winner")
        mine = "white" if self.my_color == chess.WHITE else "black"
        outcome = "draw" if winner is None else ("win" if winner == mine else "loss")
        log.info("Game %s finished: status=%s winner=%s -> %s (%d plies)", self.game_id, status, winner, outcome, len(moves))
        if self.cfg.goodbye:
            self._safe(lambda: self.client.bots.post_message(self.game_id, self.cfg.goodbye))
        try:
            self._learn(moves, str(status), winner)
        except Exception:
            log.exception("Could not store game %s", self.game_id)

    def _learn(self, moves: List[str], status: str, winner: Optional[str]) -> None:
        if not moves:
            return
        board = self._build_board([])
        for uci in moves:
            board.push_uci(uci)
        if self.cfg.save_pgn:
            self.bot.append_pgn(self.game_id, board, self.white, self.black, status, winner, self.rated)
        if not self.cfg.learn_from_games or status not in self.cfg.learn_statuses:
            log.info("Game %s not used for learning (status=%s)", self.game_id, status)
            return
        white_result = 1.0 if winner == "white" else -1.0 if winner == "black" else 0.0
        board = self._build_board([])
        rec = GameRecorder()
        for uci in moves:
            ours = board.turn == self.my_color and len(board.move_stack) in self.search_log
            if ours:
                idx, val = self.search_log[len(board.move_stack)]
                rec.add(encode_board(board), idx, val, board.turn)
            elif self.cfg.learn_opponent_positions:
                rec.add(encode_board(board), None, None, board.turn)  # value-only sample
            board.push_uci(uci)
        shard = rec.finalize(white_result)
        if shard is not None:
            path = self.bot.store.save("live", shard)
            log.info("Stored %d positions from game %s -> %s", len(rec), self.game_id, path.name)

    def _safe(self, fn) -> None:
        try:
            fn()
        except (ApiError, *NETWORK_ERRORS) as exc:
            log.debug("Non-fatal API error: %s", exc)


# =============================================================================== the bot
class LichessBot:
    def __init__(self, cfg: Config, token: Optional[str] = None):
        token = token or os.environ.get("LICHESS_TOKEN")
        if not token:
            raise SystemExit("Set the LICHESS_TOKEN environment variable (token with the bot:play scope).")
        self.cfg = cfg
        # LICHESS_BASE_URL is only for tests / self-hosted Lichess instances
        self.client = berserk.Client(session=berserk.TokenSession(token), base_url=os.environ.get("LICHESS_BASE_URL") or None)
        account = self.client.account.get()
        self.my_id = str(account["id"]).lower()
        self.username = account.get("username", self.my_id)
        if account.get("title") != "BOT":
            raise SystemExit(f"Account '{self.username}' is not a BOT account yet. Run: python main.py upgrade")
        log.info("Logged in as BOT account %s", self.username)

        self.ckpt = CheckpointManager(cfg.models_dir)
        self.ckpt.ensure_initial_best(cfg.model)
        self.evaluator: NNEvaluator = self.ckpt.load_best_evaluator(cfg.lichess.device)
        log.info("Loaded best model: version %d", self.evaluator.version)
        self.store = ReplayStore(cfg.data_dir)
        self.policy = ChallengePolicy(cfg.lichess, self.my_id)
        self.stop_event = threading.Event()
        self._lock = threading.Lock()
        self._sessions: Dict[str, threading.Thread] = {}
        self._pending_accepts: Dict[str, float] = {}
        self._pgn_lock = threading.Lock()
        self._reload_lock = threading.Lock()
        self._last_reload = time.time()

    # ---------------------------------------------------------------- model hot reload
    def reload_model_if_due(self) -> None:
        if time.time() - self._last_reload < self.cfg.lichess.model_reload_interval_s:
            return
        if self._reload_lock.acquire(blocking=False):
            try:
                self._last_reload = time.time()
                self.ckpt.refresh_evaluator(self.evaluator)
            except Exception:
                log.exception("Model reload failed - keeping the current weights")
            finally:
                self._reload_lock.release()

    # ---------------------------------------------------------------- bookkeeping
    def _busy_slots(self) -> int:
        now = time.time()
        with self._lock:
            self._pending_accepts = {k: t for k, t in self._pending_accepts.items() if now - t < 30}
            return len(self._sessions) + len(self._pending_accepts)

    def start_game(self, game_id: str) -> None:
        with self._lock:
            if game_id in self._sessions:
                return
            session = GameSession(self, game_id)
            thread = threading.Thread(target=session.run, name=f"game-{game_id}", daemon=True)
            self._sessions[game_id] = thread
            self._pending_accepts.pop(game_id, None)
        thread.start()

    def game_ended(self, game_id: str) -> None:
        with self._lock:
            self._sessions.pop(game_id, None)

    def append_pgn(self, game_id: str, board: chess.Board, white: Dict, black: Dict, status: str,
                   winner: Optional[str], rated: bool) -> None:
        game = chess.pgn.Game.from_board(board)
        game.headers["Event"] = "Lichess rated game" if rated else "Lichess casual game"
        game.headers["Site"] = f"https://lichess.org/{game_id}"
        game.headers["Date"] = time.strftime("%Y.%m.%d")
        game.headers["White"] = str(white.get("name") or white.get("id") or "?")
        game.headers["Black"] = str(black.get("name") or black.get("id") or "?")
        game.headers["Result"] = {"white": "1-0", "black": "0-1"}.get(winner or "", "1/2-1/2" if status in ("draw", "stalemate") else "*")
        game.headers["Termination"] = status
        path = self.cfg.data_dir / "pgn" / "live_games.pgn"
        with self._pgn_lock, open(path, "a", encoding="utf-8") as fh:
            print(game, file=fh, end="\n\n")

    # ---------------------------------------------------------------- events
    def _on_challenge(self, ch: Dict[str, Any]) -> None:
        if ch.get("status", "created") != "created":
            return
        cid = ch["id"]
        decision = self.policy.evaluate(ch, self._busy_slots())
        who = (ch.get("challenger") or {}).get("name", "?")
        if decision.note == "own challenge":
            return
        if decision.accept:
            log.info("Accepting challenge %s from %s (%s, %s)", cid, who, ch.get("speed"), "rated" if ch.get("rated") else "casual")
            try:
                with self._lock:
                    self._pending_accepts[cid] = time.time()
                self.client.bots.accept_challenge(cid)
            except (ApiError, *NETWORK_ERRORS) as exc:
                log.warning("Could not accept %s: %s", cid, exc)
                with self._lock:
                    self._pending_accepts.pop(cid, None)
        else:
            log.info("Declining challenge %s from %s: %s", cid, who, decision.note)
            try:
                self.client.bots.decline_challenge(cid, reason=decision.decline_reason)  # type: ignore[arg-type]
            except (ApiError, *NETWORK_ERRORS) as exc:
                log.debug("Could not decline %s: %s", cid, exc)

    def _dispatch(self, event: Dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "challenge":
            self._on_challenge(event["challenge"])
        elif kind == "gameStart":
            game = event.get("game", {})
            self.start_game(game.get("gameId") or game.get("id"))
        elif kind == "gameFinish":
            log.debug("gameFinish %s", (event.get("game") or {}).get("gameId"))

    def _resume_ongoing(self) -> None:
        try:
            for g in self.client.games.get_ongoing(10):
                log.info("Resuming ongoing game %s", g["gameId"])
                self.start_game(g["gameId"])
        except (ApiError, *NETWORK_ERRORS) as exc:
            log.warning("Could not list ongoing games: %s", exc)

    def run(self) -> None:
        backoff = 1.0
        log.info("Listening for challenges (max %d concurrent game(s))...", self.cfg.lichess.max_concurrent_games)
        while not self.stop_event.is_set():
            try:
                self._resume_ongoing()
                for event in self.client.bots.stream_incoming_events():
                    backoff = 1.0
                    try:
                        self._dispatch(event)
                    except Exception:
                        log.exception("Error while handling event %s", event.get("type"))
                    if self.stop_event.is_set():
                        break
                if not self.stop_event.is_set():
                    log.warning("Event stream closed - reconnecting")
                    time.sleep(backoff)
            except ResponseError as exc:
                wait = 60.0 if exc.status_code == 429 else backoff
                if exc.status_code == 401:
                    raise SystemExit("Lichess rejected the token (401). Check LICHESS_TOKEN and the bot:play scope.")
                log.warning("Event stream HTTP %s - retry in %.0fs", exc.status_code, wait)
                self.stop_event.wait(wait)
                backoff = min(backoff * 2, 60.0)
            except NETWORK_ERRORS as exc:
                log.warning("Connection lost (%s) - retry in %.0fs", exc, backoff)
                self.stop_event.wait(backoff)
                backoff = min(backoff * 2, 60.0)
        self.shutdown()

    def shutdown(self) -> None:
        log.info("Shutting down - waiting for %d game thread(s)", len(self._sessions))
        for t in list(self._sessions.values()):
            t.join(timeout=10)


def upgrade_account(token: Optional[str] = None) -> None:
    token = token or os.environ.get("LICHESS_TOKEN")
    if not token:
        raise SystemExit("Set LICHESS_TOKEN first.")
    client = berserk.Client(session=berserk.TokenSession(token))
    client.account.upgrade_to_bot()
    log.info("Account upgraded to a BOT account (this is permanent).")


def main_bot(cfg: Config) -> None:
    import signal
    import torch

    setup_logging("bot", cfg.logs_dir)
    set_seed(cfg.seed)
    torch.set_num_threads(cfg.lichess.torch_threads)
    bot = LichessBot(cfg)

    def handler(signum, _frame):
        log.info("Signal %s - stopping", signum)
        bot.stop_event.set()

    signal.signal(signal.SIGINT, handler)
    signal.signal(signal.SIGTERM, handler)
    bot.run()


if __name__ == "__main__":  # pragma: no cover
    main_bot(load_config())
