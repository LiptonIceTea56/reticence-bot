"""Replay data: immutable per-game shards on disk + an in-memory sampling buffer.

Process safety: producers (self-play workers, the Lichess bot) only ever *create new* shard files, written
atomically (temp file + ``os.replace``). The trainer only reads complete shards. No file is modified in place,
so no locking is needed between processes.

A shard holds one game: ``planes`` (bit-packed), sparse MCTS policy (top-K visited moves), the game result
``z`` from the side-to-move's point of view, and ``has_pol`` (False => value-only sample, e.g. opponent turns
in live games).
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import chess
import numpy as np

from .board_encoder import encode_board, pack_planes, unpack_planes
from .utils import atomic_write

log = logging.getLogger(__name__)

TOP_K = 64
KEYS = ("planes", "pol_idx", "pol_val", "z", "has_pol")
Shard = Dict[str, np.ndarray]


class GameRecorder:
    """Collects the positions of one game; ``finalize`` turns the result into per-position value targets."""

    def __init__(self) -> None:
        self.planes: List[np.ndarray] = []
        self.pol_idx: List[np.ndarray] = []
        self.pol_val: List[np.ndarray] = []
        self.has_pol: List[bool] = []
        self.turn: List[bool] = []
        self.search_value: List[float] = []

    def __len__(self) -> int:
        return len(self.planes)

    def add(self, planes: np.ndarray, pol_idx: Optional[np.ndarray], pol_val: Optional[np.ndarray], turn: chess.Color,
            search_value: float = 0.0) -> None:
        has = pol_idx is not None
        self.planes.append(planes)
        self.pol_idx.append(pol_idx if has else np.zeros(TOP_K, dtype=np.int16))
        self.pol_val.append(pol_val if has else np.zeros(TOP_K, dtype=np.float16))
        self.has_pol.append(has)
        self.turn.append(turn)
        self.search_value.append(search_value)

    def finalize(self, white_result: float, value_mix: float = 0.0) -> Optional[Shard]:
        """``white_result``: +1 White won, -1 Black won, 0 draw. ``value_mix`` blends in the search value."""
        if not self.planes:
            return None
        sign = np.array([1.0 if t == chess.WHITE else -1.0 for t in self.turn], dtype=np.float32)
        z = sign * np.float32(white_result)
        if value_mix > 0:
            z = (1.0 - value_mix) * z + value_mix * np.array(self.search_value, dtype=np.float32)
        return {
            "planes": pack_planes(np.stack(self.planes)),
            "pol_idx": np.stack(self.pol_idx).astype(np.int16),
            "pol_val": np.stack(self.pol_val).astype(np.float16),
            "z": np.clip(z, -1.0, 1.0).astype(np.float32),
            "has_pol": np.array(self.has_pol, dtype=np.uint8),
        }


class ReplayStore:
    """Directory of ``<source>_<time_ns>_<pid>_<rand>.npz`` shards (sources: selfplay, live, ...)."""

    def __init__(self, data_dir: str | Path):
        self.dir = Path(data_dir) / "replay"
        self.dir.mkdir(parents=True, exist_ok=True)

    def save(self, source: str, shard: Shard) -> Path:
        path = self.dir / f"{source}_{time.time_ns():020d}_{os.getpid()}_{uuid.uuid4().hex[:6]}.npz"
        atomic_write(path, lambda fh: np.savez_compressed(fh, **{k: shard[k] for k in KEYS}))
        return path

    def shards(self, source: str) -> List[Path]:
        return sorted(self.dir.glob(f"{source}_*.npz"))

    @staticmethod
    def load(path: Path) -> Shard:
        with np.load(path, allow_pickle=False) as f:
            return {k: f[k] for k in KEYS}


class _Pool:
    """Concatenated arrays of the newest shards, trimmed (whole shards) to ``capacity`` positions."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.files: List[Tuple[Path, int]] = []
        self.data: Optional[Shard] = None

    def __len__(self) -> int:
        return 0 if self.data is None else len(self.data["z"])

    def add(self, items: List[Tuple[Path, Shard]]) -> List[Path]:
        chunks = ([self.data] if self.data is not None else []) + [s for _, s in items]
        merged = {k: np.concatenate([c[k] for c in chunks]) for k in KEYS}
        self.files += [(p, len(s["z"])) for p, s in items]
        total, drop, evicted = len(merged["z"]), 0, []
        while len(self.files) > 1 and total - self.files[0][1] >= self.capacity:
            p, n = self.files.pop(0)
            total -= n
            drop += n
            evicted.append(p)
        self.data = {k: v[drop:].copy() for k, v in merged.items()} if drop else merged
        return evicted

    def take(self, idx: np.ndarray) -> Shard:
        assert self.data is not None
        return {k: v[idx] for k, v in self.data.items()}


class ReplayBuffer:
    def __init__(self, store: ReplayStore, cap_selfplay: int, cap_live: int, delete_evicted_selfplay: bool = True):
        self.store = store
        self.pools = {"selfplay": _Pool(cap_selfplay), "live": _Pool(cap_live)}
        self.delete_evicted = delete_evicted_selfplay
        self._seen: set[Path] = set()

    def __len__(self) -> int:
        return sum(len(p) for p in self.pools.values())

    def sizes(self) -> Dict[str, int]:
        return {k: len(p) for k, p in self.pools.items()}

    def refresh(self) -> int:
        """Load shards that appeared since the last call. Returns the number of new positions."""
        added = 0
        for source, pool in self.pools.items():
            paths = [p for p in self.store.shards(source) if p not in self._seen]
            if not paths:
                continue
            first_load = len(pool) == 0 and not pool.files
            if first_load:  # newest-first until the pool is full; older shards are never read
                paths = paths[::-1]
            loaded: List[Tuple[Path, Shard]] = []
            count = 0
            for p in paths:
                self._seen.add(p)
                if first_load and count >= pool.capacity:
                    continue
                try:
                    shard = self.store.load(p)
                except Exception as exc:  # corrupt / foreign file
                    log.warning("Skipping unreadable shard %s: %s", p.name, exc)
                    continue
                loaded.append((p, shard))
                count += len(shard["z"])
            if first_load:
                loaded.reverse()
            if loaded:
                evicted = pool.add(loaded)
                added += count
                if source == "selfplay" and self.delete_evicted:
                    for p in evicted:
                        try:
                            p.unlink()
                        except OSError:
                            pass
        return added

    def sample(self, batch_size: int, live_fraction: float, rng: np.random.Generator) -> Dict[str, np.ndarray]:
        sp, lv = self.pools["selfplay"], self.pools["live"]
        n_live = int(round(batch_size * live_fraction)) if len(lv) else 0
        n_sp = batch_size - n_live
        if len(sp) == 0:
            n_sp, n_live = 0, batch_size
        parts = []
        for pool, n in ((sp, n_sp), (lv, n_live)):
            if n > 0 and len(pool):
                parts.append(pool.take(rng.integers(0, len(pool), size=n)))
        batch = {k: np.concatenate([p[k] for p in parts]) for k in KEYS}
        batch["planes"] = unpack_planes(batch["planes"])
        return batch


def make_shard_from_arrays(planes_u8: np.ndarray, pol_idx: np.ndarray, pol_val: np.ndarray, z: np.ndarray,
                           has_pol: np.ndarray) -> Shard:
    """Build a shard from unpacked arrays (used by the pretraining pipelines)."""
    return {
        "planes": pack_planes(planes_u8),
        "pol_idx": pol_idx.astype(np.int16),
        "pol_val": pol_val.astype(np.float16),
        "z": z.astype(np.float32),
        "has_pol": has_pol.astype(np.uint8),
    }


__all__ = ["GameRecorder", "ReplayStore", "ReplayBuffer", "TOP_K", "encode_board", "make_shard_from_arrays"]
