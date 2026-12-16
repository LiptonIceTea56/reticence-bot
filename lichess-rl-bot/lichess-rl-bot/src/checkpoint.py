"""Checkpointing: ``latest.pt`` (resume training), ``best.pt`` (what plays / generates data), periodic snapshots.

All files are written atomically. ``best.pt`` is the single file that self-play workers and the Lichess bot
watch (by mtime) to hot-reload newer weights.
"""
from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from filelock import FileLock

from .config import ModelCfg
from .model import NNEvaluator, build_model
from .utils import atomic_write

log = logging.getLogger(__name__)


class CheckpointManager:
    def __init__(self, models_dir: str | Path, keep: int = 5):
        self.dir = Path(models_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "checkpoints").mkdir(exist_ok=True)
        self.keep = keep
        self.latest_path = self.dir / "latest.pt"
        self.best_path = self.dir / "best.pt"
        self.meta_path = self.dir / "best.json"
        self._init_lock = FileLock(str(self.dir / ".init.lock"))

    # ------------------------------------------------------------------ saving
    @staticmethod
    def _payload(model: torch.nn.Module, model_cfg: ModelCfg, **extra: Any) -> Dict[str, Any]:
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        return {"model": state, "model_cfg": asdict(model_cfg), "saved_at": time.time(), **extra}

    def _save(self, payload: Dict[str, Any], path: Path) -> None:
        atomic_write(path, lambda fh: torch.save(payload, fh))

    def save_latest(self, model, model_cfg: ModelCfg, optimizer, step: int, cycle: int, version: int) -> None:
        payload = self._payload(model, model_cfg, step=step, cycle=cycle, version=version,
                                optimizer=optimizer.state_dict())
        self._save(payload, self.latest_path)

    def save_periodic(self, model, model_cfg: ModelCfg, step: int, version: int) -> Path:
        path = self.dir / "checkpoints" / f"ckpt_{step:09d}.pt"
        self._save(self._payload(model, model_cfg, step=step, version=version), path)
        for old in sorted((self.dir / "checkpoints").glob("ckpt_*.pt"))[: -self.keep]:
            old.unlink(missing_ok=True)
        return path

    def save_best(self, model, model_cfg: ModelCfg, version: int, step: int, score: Optional[float] = None) -> None:
        self._save(self._payload(model, model_cfg, step=step, version=version, score=score), self.best_path)
        meta = {"version": version, "step": step, "score_vs_previous_best": score, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        atomic_write(self.meta_path, lambda fh: fh.write(json.dumps(meta, indent=2).encode()))
        log.info("Saved best model: version=%d step=%d score=%s", version, step, score)

    # ------------------------------------------------------------------ loading
    @staticmethod
    def _load(path: Path) -> Optional[Dict[str, Any]]:
        if not path.exists():
            return None
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:
            log.error("Could not read checkpoint %s: %s", path, exc)
            return None

    def load_latest(self) -> Optional[Dict[str, Any]]:
        return self._load(self.latest_path)

    def load_best(self) -> Optional[Dict[str, Any]]:
        return self._load(self.best_path)

    def best_stamp(self) -> Optional[int]:
        try:
            return os.stat(self.best_path).st_mtime_ns
        except FileNotFoundError:
            return None

    # ------------------------------------------------------------------ helpers
    def ensure_initial_best(self, model_cfg: ModelCfg) -> None:
        """Create a randomly initialised ``best.pt`` (version 0) if none exists. Safe across processes."""
        with self._init_lock:
            if self.best_path.exists():
                return
            log.warning("No best.pt found - creating a RANDOM model (version 0). Run `pretrain` for a sensible start.")
            self.save_best(build_model(model_cfg), model_cfg, version=0, step=0)

    def refresh_evaluator(self, evaluator: NNEvaluator) -> bool:
        """Hot-reload ``best.pt`` into ``evaluator`` if it changed on disk. Returns True when reloaded."""
        stamp = self.best_stamp()
        if stamp is None or stamp == evaluator.stamp:
            return False
        ckpt = self.load_best()
        if ckpt is None:
            return False
        evaluator.load_checkpoint(ckpt)
        evaluator.stamp = stamp
        log.info("Loaded best model version %d", evaluator.version)
        return True

    def load_best_evaluator(self, device: str = "cpu") -> NNEvaluator:
        ckpt = self.load_best()
        if ckpt is None:
            raise FileNotFoundError(f"{self.best_path} missing or unreadable")
        ev = NNEvaluator.from_checkpoint(ckpt, device)
        ev.stamp = self.best_stamp()
        return ev
