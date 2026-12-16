"""Small shared helpers: logging, atomic file writes, seeding."""
from __future__ import annotations

import logging
import os
import random
import sys
import uuid
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Callable, IO, Optional

import numpy as np


def setup_logging(name: str, log_dir: Optional[str | Path] = None, level: int = logging.INFO) -> None:
    """Console + (optional) rotating file log. One file per process name, so processes never share a file."""
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s")
    for h in list(root.handlers):
        if getattr(h, "_chessbot", False):
            root.removeHandler(h)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    sh._chessbot = True  # type: ignore[attr-defined]
    root.addHandler(sh)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = RotatingFileHandler(Path(log_dir) / f"{name}.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(fmt)
        fh._chessbot = True  # type: ignore[attr-defined]
        root.addHandler(fh)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def atomic_write(path: str | Path, writer: Callable[[IO[bytes]], None]) -> None:
    """Write via a temp file + ``os.replace`` so readers never observe a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "wb") as fh:
            writer(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:  # pragma: no cover
        pass
