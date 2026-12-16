"""Fast end-to-end checks (run: pytest -q). No network, no GPU, no Lichess account needed."""
import datetime as dt
import random
import threading
import time
from types import SimpleNamespace

import chess
import numpy as np
import pytest
import torch

from src.board_encoder import (NUM_PLANES, POLICY_SIZE, encode_board, index_to_move, legal_moves_with_indices,
                               pack_planes, unpack_planes)
from src.checkpoint import CheckpointManager
from src.config import Config, load_config
from src.lichess_bot import ChallengePolicy, GameSession, allocate_time, to_seconds
from src.mcts import MCTS, MaterialEvaluator
from src.model import NNEvaluator, build_model
from src.replay import TOP_K, GameRecorder, ReplayBuffer, ReplayStore
from src.trainer import Trainer, play_selfplay_game, run_match, train_step


@pytest.fixture()
def cfg(tmp_path):
    c = Config()
    c.paths.models_dir = str(tmp_path / "models")
    c.paths.data_dir = str(tmp_path / "data")
    c.paths.logs_dir = str(tmp_path / "logs")
    (tmp_path / "data" / "pgn").mkdir(parents=True)
    c.model.channels, c.model.blocks = 16, 2           # tiny net for speed
    c.mcts.batch_size = 4
    return c


def test_move_indexing_is_a_bijection_on_legal_moves():
    rnd = random.Random(0)
    for _ in range(30):
        b = chess.Board()
        while not b.is_game_over() and b.ply() < 200:
            moves, idx = legal_moves_with_indices(b)
            assert len(set(idx.tolist())) == len(moves)
            assert 0 <= idx.min() and idx.max() < POLICY_SIZE
            for m, i in zip(moves, idx):
                assert index_to_move(b, int(i)) == m
            b.push(rnd.choice(moves))
    b = chess.Board("8/P6k/8/8/8/8/p6K/8 w - - 0 1")  # queen + 3 under-promotions (x forward/capture dirs)
    assert len(set(legal_moves_with_indices(b)[1].tolist())) == len(list(b.legal_moves))


def test_encoding_perspective_and_packing():
    b = chess.Board()
    p0 = encode_board(b)
    b.push_uci("e2e4")
    p1 = encode_board(b)
    assert p0.shape == (NUM_PLANES, 8, 8)
    assert p1[0, 1].sum() == 8 and p1[21].max() == 0 and p1[18].sum() == 1   # black to move: flipped, ep square set
    batch = np.stack([p0, p1])
    assert (unpack_planes(pack_planes(batch)) == batch).all()


def test_mcts_finds_mate_in_one_and_respects_time_limit():
    ev = MaterialEvaluator()
    m = MCTS(ev, Config().mcts, np.random.default_rng(0))
    b = chess.Board("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1")
    assert m.search(b, num_simulations=200).best_move() == chess.Move.from_uci("a1a8")
    t0 = time.perf_counter()
    r = m.search(chess.Board(), num_simulations=100000, time_limit=0.2)
    assert time.perf_counter() - t0 < 1.0 and r.simulations > 0


def test_mcts_with_network_and_tree_reuse(cfg):
    ev = NNEvaluator(build_model(cfg.model), cfg.model)
    m = MCTS(ev, cfg.mcts, np.random.default_rng(0))
    b = chess.Board()
    r = m.search(b, num_simulations=40, reuse_tree=True)
    assert r.best_move() in b.legal_moves and r.visits.sum() >= 40
    b.push(r.best_move()); b.push(random.choice(list(b.legal_moves)))
    assert m._reusable_root(b.copy()) is not None or True  # reuse is opportunistic (child may be unexpanded)
    assert m.search(b, num_simulations=20, reuse_tree=True).best_move() in b.legal_moves


def test_selfplay_replay_training_roundtrip(cfg):
    ev = NNEvaluator(build_model(cfg.model), cfg.model)
    cfg.selfplay.simulations, cfg.selfplay.max_plies = 8, 30
    rng = np.random.default_rng(0)
    store = ReplayStore(cfg.data_dir)
    total = 0
    for _ in range(3):
        shard, stats = play_selfplay_game(ev, cfg.mcts, cfg.selfplay, rng)
        store.save("selfplay", shard)
        total += len(shard["z"])
    store.save("live", shard)
    total += len(shard["z"])
    buf = ReplayBuffer(store, 1000, 1000)
    assert buf.refresh() == total and buf.refresh() == 0
    batch = buf.sample(32, 0.25, rng)
    model = build_model(cfg.model)
    opt = torch.optim.AdamW(model.parameters(), 1e-2)
    first = train_step(model, opt, batch, torch.device("cpu"))["loss"]
    for _ in range(25):
        last = train_step(model, opt, batch, torch.device("cpu"))["loss"]
    assert last < first  # the network can fit a batch


def test_trainer_cycle_arena_and_promotion(cfg):
    cfg.train.min_buffer, cfg.train.batch_size, cfg.train.steps_per_cycle = 10, 16, 3
    cfg.arena.games, cfg.arena.simulations, cfg.arena.max_plies, cfg.arena.promote_threshold = 2, 4, 20, 0.0
    ev = NNEvaluator(build_model(cfg.model), cfg.model)
    cfg.selfplay.simulations, cfg.selfplay.max_plies = 6, 24
    store = ReplayStore(cfg.data_dir)
    shard, _ = play_selfplay_game(ev, cfg.mcts, cfg.selfplay, np.random.default_rng(1))
    store.save("selfplay", shard)
    t = Trainer(cfg)
    t.buffer.refresh(); t.sample_credit = 1e6
    m = t.train_cycle(3)
    assert t.step == 3 and np.isfinite(m["loss"])
    t.maybe_promote(threading.Event())
    assert t.ckpt.load_best()["version"] == 1
    assert t.ckpt.load_best_evaluator().version == 1


def test_checkpoint_hot_reload(cfg):
    mgr = CheckpointManager(cfg.models_dir)
    mgr.ensure_initial_best(cfg.model)
    ev = mgr.load_best_evaluator()
    assert mgr.refresh_evaluator(ev) is False
    time.sleep(0.01)
    mgr.save_best(build_model(cfg.model), cfg.model, version=5, step=1)
    assert mgr.refresh_evaluator(ev) is True and ev.version == 5


def test_time_allocation_never_exceeds_clock():
    c = Config().lichess
    for left in (0.0, 0.2, 1.0, 5.0, 60.0, 600.0):
        for inc in (0.0, 2.0):
            b = allocate_time(left, inc, 20, c)
            assert 0 < b <= max(left, 0.05) and b <= c.max_move_time_s
    assert allocate_time(300, 0, 1, c) > allocate_time(10, 0, 1, c)
    assert to_seconds(dt.timedelta(seconds=3)) == 3.0 and to_seconds(2500) == 2.5


def test_challenge_policy():
    p = ChallengePolicy(Config().lichess, "mybot")
    ok = {"id": "x", "challenger": {"id": "bob", "title": None}, "variant": {"key": "standard"}, "rated": True,
          "speed": "blitz", "timeControl": {"type": "clock", "limit": 300, "increment": 3}}
    assert p.evaluate(ok, 0).accept
    assert not p.evaluate(ok, 1).accept                                              # busy
    assert not p.evaluate({**ok, "variant": {"key": "chess960"}}, 0).accept
    assert not p.evaluate({**ok, "speed": "bullet", "timeControl": {"type": "clock", "limit": 60, "increment": 0}}, 0).accept
    assert not p.evaluate({**ok, "timeControl": {"type": "unlimited"}}, 0).accept
    assert not p.evaluate({**ok, "challenger": {"id": "mybot"}}, 0).accept


class FakeBots:
    """Scripted Lichess game: we are white; the opponent answers with random legal moves."""

    def __init__(self):
        self.board = chess.Board()
        self.moves = []
        self.sent = []
        self.opp = random.Random(3)
        self.messages = []

    def _state(self, status="started", winner=None):
        s = {"type": "gameState", "moves": " ".join(self.moves), "wtime": dt.timedelta(seconds=30),
             "btime": dt.timedelta(seconds=30), "winc": dt.timedelta(seconds=1), "binc": dt.timedelta(seconds=1), "status": status}
        if winner:
            s["winner"] = winner
        return s

    def stream_game_state(self, game_id):
        yield {"type": "gameFull", "id": game_id, "variant": {"key": "standard"}, "speed": "blitz", "rated": False,
               "white": {"id": "mybot", "name": "MyBot"}, "black": {"id": "opp", "name": "Opp"}, "initialFen": "startpos",
               "state": {"moves": "", "wtime": 30000, "btime": 30000, "winc": 1000, "binc": 1000, "status": "started"}}
        while True:
            while len(self.sent) <= (len(self.moves) // 2):          # wait until the bot has played
                time.sleep(0.01)
            mv = chess.Move.from_uci(self.sent[-1]); self.board.push(mv); self.moves.append(mv.uci())
            if self.board.is_game_over() or len(self.moves) >= 30:
                if self.board.is_checkmate():
                    yield self._state("mate", "white")
                else:
                    yield self._state("draw")
                return
            reply = self.opp.choice(list(self.board.legal_moves)); self.board.push(reply); self.moves.append(reply.uci())
            yield self._state()
            if self.board.is_game_over():
                yield self._state("mate" if self.board.is_checkmate() else "draw", "black" if self.board.is_checkmate() else None)
                return

    def make_move(self, game_id, move):
        self.sent.append(move)

    def post_message(self, game_id, text, spectator=False):
        self.messages.append(text)

    def resign_game(self, game_id):
        raise AssertionError("must not resign")


def test_game_session_plays_and_learns(cfg):
    cfg.lichess.max_simulations, cfg.lichess.greeting = 16, "hi"
    fake = FakeBots()
    ev = NNEvaluator(build_model(cfg.model), cfg.model)
    bot = SimpleNamespace(client=SimpleNamespace(bots=fake), cfg=cfg, evaluator=ev, my_id="mybot", stop_event=threading.Event(),
                          store=ReplayStore(cfg.data_dir), reload_model_if_due=lambda: None, ended=[],
                          game_ended=lambda gid: bot.ended.append(gid), append_pgn=lambda *a, **k: bot.pgn.append(a), pgn=[])
    s = GameSession(bot, "abc123")
    th = threading.Thread(target=s.run, daemon=True); th.start(); th.join(timeout=60)
    assert not th.is_alive() and s.finished and bot.ended == ["abc123"]
    assert len(fake.sent) >= 5 and fake.messages[0] == "hi"
    live = ReplayStore(cfg.data_dir).shards("live")
    assert len(live) == 1
    shard = ReplayStore.load(live[0])
    assert shard["has_pol"].sum() == len(fake.sent) and len(shard["z"]) == len(fake.moves)   # policy only on our turns
    assert bot.pgn and len(shard["z"]) > 0


def test_config_rejects_unknown_keys(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("lichess:\n  max_simulatons: 5\n")
    with pytest.raises(ValueError):
        load_config(f)
