"""Integration test: the real LichessBot + berserk talking HTTP to a local mock of the Lichess API."""
import json
import random
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import pytest

from src.config import Config
from src.lichess_bot import LichessBot
from src.replay import ReplayStore


class MockLichess:
    def __init__(self):
        self.board = chess.Board()
        self.bot_moves, self.accepted, self.declined, self.chat = [], [], [], []
        self.illegal = []
        self.cv = threading.Condition()
        self.done = threading.Event()

    def challenge(self, cid, limit, speed):
        return {"type": "challenge", "challenge": {"id": cid, "status": "created", "challenger": {"id": "opp", "name": "Opp", "title": None},
                "variant": {"key": "standard"}, "rated": False, "speed": speed,
                "timeControl": {"type": "clock", "limit": limit, "increment": 2, "show": f"{limit // 60}+2"}}}


def make_handler(m: MockLichess):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # real Lichess streams NDJSON with chunked transfer-encoding

        def log_message(self, *a): pass

        def _json(self, obj):
            data = json.dumps(obj).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data))); self.end_headers()
            self.wfile.write(data)

        def _chunk(self, data: bytes):
            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data)); self.wfile.flush()

        def _line(self, obj):
            self._chunk((json.dumps(obj) + "\n").encode())

        def do_GET(self):
            if self.path == "/api/account":
                return self._json({"id": "mybot", "username": "MyBot", "title": "BOT"})
            if self.path.startswith("/api/account/playing"):
                return self._json({"nowPlaying": []})
            self.send_response(200); self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked"); self.end_headers()
            self.close_connection = True
            if self.path == "/api/stream/event":
                self._line(m.challenge("bullet1", 60, "bullet"))      # must be declined
                self._line(m.challenge("game1", 300, "blitz"))        # must be accepted
                while not m.accepted:
                    time.sleep(0.02)
                self._line({"type": "gameStart", "game": {"gameId": "game1", "id": "game1"}})
                while not m.done.is_set():
                    self._chunk(b"\n"); time.sleep(0.2)
            elif self.path == "/api/bot/game/stream/game1":
                rnd, white_first = random.Random(1), chess.Move.from_uci("e2e4")
                m.board.push(white_first)
                def state(status="started", winner=None):
                    s = {"type": "gameState", "moves": " ".join(x.uci() for x in m.board.move_stack), "wtime": 29000,
                         "btime": 29000, "winc": 2000, "binc": 2000, "status": status}
                    if winner: s["winner"] = winner
                    return s
                self._line({"type": "gameFull", "id": "game1", "variant": {"key": "standard"}, "speed": "blitz", "rated": False,
                            "white": {"id": "opp", "name": "Opp"}, "black": {"id": "mybot", "name": "MyBot"},
                            "initialFen": "startpos", "state": state()})
                while True:
                    with m.cv:
                        m.cv.wait_for(lambda: len(m.bot_moves) * 1 > (len(m.board.move_stack) - 1) // 2 or m.done.is_set(), timeout=30)
                    if m.done.is_set():
                        return
                    mv = chess.Move.from_uci(m.bot_moves[-1])
                    if mv not in m.board.legal_moves:
                        m.illegal.append(mv.uci()); return
                    m.board.push(mv)
                    if m.board.ply() >= 24 or m.board.is_game_over():
                        self._line(state("draw")); return
                    m.board.push(rnd.choice(list(m.board.legal_moves)))
                    if m.board.is_game_over():
                        self._line(state("mate", "white")); return
                    self._line(state())

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0)); body = self.rfile.read(n).decode() if n else ""
            parts = self.path.strip("/").split("/")
            if parts[:2] == ["api", "challenge"] and parts[3] == "accept":
                m.accepted.append(parts[2])
            elif parts[:2] == ["api", "challenge"] and parts[3] == "decline":
                m.declined.append((parts[2], body))
            elif "move" in parts:
                with m.cv:
                    m.bot_moves.append(parts[-1]); m.cv.notify_all()
            elif parts[-1] == "chat":
                m.chat.append(body)
            self._json({"ok": True})
    return H


def test_bot_against_mock_lichess(tmp_path, monkeypatch):
    mock = MockLichess()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(mock))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LICHESS_BASE_URL", f"http://127.0.0.1:{server.server_port}")

    cfg = Config()
    cfg.paths.models_dir, cfg.paths.data_dir = str(tmp_path / "models"), str(tmp_path / "data")
    (tmp_path / "data" / "pgn").mkdir(parents=True)
    cfg.model.channels, cfg.model.blocks = 16, 2
    cfg.lichess.max_simulations = 12
    bot = LichessBot(cfg, token="lip_test")
    t = threading.Thread(target=bot.run, daemon=True); t.start()

    deadline = time.time() + 60
    while time.time() < deadline and not (ReplayStore(cfg.data_dir).shards("live")):
        time.sleep(0.2)
    bot.stop_event.set(); mock.done.set()
    with mock.cv:
        mock.cv.notify_all()
    t.join(timeout=15)
    server.shutdown()

    assert mock.accepted == ["game1"]
    assert [d[0] for d in mock.declined] == ["bullet1"] and "timeControl" in mock.declined[0][1]
    assert not mock.illegal and len(mock.bot_moves) >= 8
    assert len(ReplayStore(cfg.data_dir).shards("live")) == 1
    assert (tmp_path / "data" / "pgn" / "live_games.pgn").read_text().count("[Site \"https://lichess.org/game1\"]") == 1
