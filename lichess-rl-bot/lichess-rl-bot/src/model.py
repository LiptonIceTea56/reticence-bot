"""Lightweight AlphaZero-style ResNet with a policy head (4672 logits) and a W/D/L value head.

Default size (64 channels x 6 blocks) is ~0.5 M parameters / ~30 M MACs per position, so a CPU
can evaluate hundreds of positions per second and train on consumer hardware.
"""
from __future__ import annotations

import copy
import logging
import threading
from dataclasses import asdict
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .board_encoder import NUM_MOVE_PLANES, NUM_PLANES, POLICY_SIZE, planes_to_float
from .config import ModelCfg

log = logging.getLogger(__name__)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        log.warning("CUDA requested but unavailable - falling back to CPU")
        return torch.device("cpu")
    return torch.device(name)


class ResBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return F.relu(x + y)


class ChessNet(nn.Module):
    """forward(x[B,22,8,8]) -> (policy_logits[B,4672], wdl_logits[B,3]).

    WDL order is (win, draw, loss) for the side to move; scalar value = P(win) - P(loss).
    """

    def __init__(self, cfg: ModelCfg):
        super().__init__()
        c = cfg.channels
        self.stem = nn.Sequential(nn.Conv2d(NUM_PLANES, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.tower = nn.Sequential(*[ResBlock(c) for _ in range(cfg.blocks)])
        # policy head
        self.p_conv = nn.Sequential(nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU())
        self.p_out = nn.Conv2d(c, NUM_MOVE_PLANES, 1)
        # value head
        self.v_conv = nn.Sequential(nn.Conv2d(c, cfg.value_filters, 1, bias=False), nn.BatchNorm2d(cfg.value_filters), nn.ReLU())
        self.v_fc1 = nn.Linear(cfg.value_filters * 64, cfg.value_hidden)
        self.v_fc2 = nn.Linear(cfg.value_hidden, 3)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
        nn.init.normal_(self.p_out.weight, std=0.01)  # near-uniform initial policy
        nn.init.zeros_(self.p_out.bias)
        nn.init.normal_(self.v_fc2.weight, std=0.01)
        nn.init.zeros_(self.v_fc2.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.tower(self.stem(x))
        policy = self.p_out(self.p_conv(h)).flatten(1)  # [B, 73*64], index = plane*64 + square
        v = self.v_conv(h).flatten(1)
        wdl = self.v_fc2(F.relu(self.v_fc1(v)))
        return policy, wdl


def build_model(cfg: ModelCfg) -> ChessNet:
    return ChessNet(cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def model_cfg_from_dict(d: Dict[str, Any]) -> ModelCfg:
    return ModelCfg(**{k: v for k, v in d.items() if k in ModelCfg.__dataclass_fields__})


class NNEvaluator:
    """Thread-safe inference wrapper used by MCTS: ``evaluate(planes_u8) -> (logits, values)``.

    One lock serialises forward passes and weight reloads, so many live games can share one model and a
    hot-reload can never happen in the middle of a forward pass.
    """

    def __init__(self, model: ChessNet, model_cfg: ModelCfg, device: str | torch.device = "cpu", version: int = 0):
        self.device = device if isinstance(device, torch.device) else resolve_device(device)
        self.model_cfg = model_cfg
        self.model = model.to(self.device).eval()
        self.version = version
        self.stamp: int | None = None  # mtime_ns of the checkpoint this evaluator was loaded from
        self._lock = threading.Lock()

    @classmethod
    def from_checkpoint(cls, ckpt: Dict[str, Any], device: str | torch.device = "cpu") -> "NNEvaluator":
        mcfg = model_cfg_from_dict(ckpt["model_cfg"])
        model = build_model(mcfg)
        model.load_state_dict(ckpt["model"])
        return cls(model, mcfg, device, version=int(ckpt.get("version", 0)))

    @classmethod
    def from_model(cls, model: ChessNet, model_cfg: ModelCfg, device: str | torch.device = "cpu", version: int = 0) -> "NNEvaluator":
        """Evaluator over an independent snapshot of ``model`` (e.g. a training candidate)."""
        return cls(copy.deepcopy(model), model_cfg, device, version)

    def load_checkpoint(self, ckpt: Dict[str, Any]) -> None:
        mcfg = model_cfg_from_dict(ckpt["model_cfg"])
        with self._lock:
            if asdict(mcfg) != asdict(self.model_cfg):
                self.model = build_model(mcfg).to(self.device)
                self.model_cfg = mcfg
            self.model.load_state_dict(ckpt["model"])
            self.model.eval()
            self.version = int(ckpt.get("version", 0))

    @torch.inference_mode()
    def evaluate(self, planes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = torch.from_numpy(planes_to_float(planes))
        with self._lock:
            logits, wdl = self.model(x.to(self.device))
            p = torch.softmax(wdl.float(), dim=1)
            value = p[:, 0] - p[:, 2]
            return logits.float().cpu().numpy(), value.cpu().numpy()


__all__ = ["ChessNet", "NNEvaluator", "build_model", "count_parameters", "resolve_device", "POLICY_SIZE"]
