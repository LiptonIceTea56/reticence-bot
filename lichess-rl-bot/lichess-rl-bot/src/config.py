"""Typed configuration loaded from ``config.yaml`` (unknown keys raise, so typos are caught)."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Dict, List

import yaml

log = logging.getLogger(__name__)


@dataclass
class PathsCfg:
    models_dir: str = "models"
    data_dir: str = "data"
    logs_dir: str = "logs"


@dataclass
class ModelCfg:
    channels: int = 64          # width of the residual tower
    blocks: int = 6             # number of residual blocks
    value_filters: int = 8      # 1x1 conv filters in the value head
    value_hidden: int = 128     # hidden units in the value head MLP


@dataclass
class MCTSCfg:
    simulations: int = 200          # default simulations per search
    batch_size: int = 8             # leaves evaluated per NN call (virtual loss batching)
    c_puct: float = 1.5
    fpu_reduction: float = 0.25     # first-play-urgency reduction for non-root nodes
    fpu_reduction_root: float = 0.0
    dirichlet_alpha: float = 0.3    # root noise (self-play only)
    dirichlet_eps: float = 0.25
    policy_temperature: float = 1.0


@dataclass
class SelfPlayCfg:
    workers: int = 2
    simulations: int = 160
    temperature: float = 1.0
    temperature_plies: int = 24      # sample from visit counts for this many plies, then play greedily
    max_plies: int = 260
    adjudicate_material: bool = True  # at max_plies, award the win to the side >= threshold pawns ahead
    adjudicate_threshold: float = 3.0
    device: str = "cpu"
    torch_threads: int = 1
    nice: int = 5                     # lower priority than live games (POSIX only)


@dataclass
class TrainCfg:
    device: str = "auto"              # auto | cpu | cuda
    torch_threads: int = 2
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    lr_milestones: List[int] = field(default_factory=lambda: [150000, 400000])
    lr_gamma: float = 0.3
    grad_clip: float = 5.0
    value_loss_weight: float = 1.0
    steps_per_cycle: int = 200
    min_buffer: int = 3000            # positions needed before training starts
    max_sample_reuse: float = 6.0     # avg. times a position may be sampled (stops over-fitting small data)
    buffer_selfplay: int = 150000     # replay capacity (positions)
    buffer_live: int = 50000
    live_fraction: float = 0.25       # share of every batch drawn from live Lichess games
    delete_evicted_selfplay: bool = True
    idle_sleep_s: float = 10.0
    checkpoint_every_steps: int = 2000
    keep_checkpoints: int = 5


@dataclass
class ArenaCfg:
    games: int = 10                   # 0 => promote unconditionally every `every_cycles`
    simulations: int = 48
    every_cycles: int = 5
    promote_threshold: float = 0.55
    max_plies: int = 200


@dataclass
class PretrainCfg:
    epochs: int = 6
    batch_size: int = 256
    lr: float = 2e-3
    weight_decay: float = 1e-4
    # heuristic bootstrap (no downloads needed)
    games: int = 300
    simulations: int = 96
    workers: int = 2
    max_plies: int = 160
    value_mix: float = 0.5            # blend of game outcome and search value for value targets
    # PGN imitation
    min_elo: int = 2000
    max_positions: int = 300000
    max_games: int = 20000


@dataclass
class LichessCfg:
    # --- challenge filtering ---
    accept_rated: bool = True
    accept_casual: bool = True
    accept_bots: bool = True
    accept_humans: bool = True
    allowed_variants: List[str] = field(default_factory=lambda: ["standard"])
    allowed_speeds: List[str] = field(default_factory=lambda: ["blitz", "rapid", "classical"])
    min_initial_seconds: int = 180
    max_initial_seconds: int = 1800
    min_increment_seconds: int = 0
    max_increment_seconds: int = 30
    max_concurrent_games: int = 1
    blacklist: List[str] = field(default_factory=list)
    whitelist: List[str] = field(default_factory=list)   # non-empty => only these users
    # --- search / clock management ---
    max_simulations: int = 1200
    move_overhead_ms: int = 350       # safety margin for network lag per move
    min_move_time_s: float = 0.05
    max_move_time_s: float = 8.0
    expected_game_moves: int = 45
    min_moves_to_go: int = 12
    increment_use: float = 0.8
    max_fraction_of_remaining: float = 0.15
    opening_temperature: float = 0.5
    opening_temperature_plies: int = 4
    reuse_tree: bool = True
    torch_threads: int = 2
    device: str = "cpu"
    model_reload_interval_s: int = 20
    # --- learning from live games ---
    learn_from_games: bool = True
    learn_statuses: List[str] = field(default_factory=lambda: ["mate", "resign", "stalemate", "draw"])
    learn_opponent_positions: bool = True   # value-only targets for the opponent's turns
    save_pgn: bool = True
    # --- chat ---
    greeting: str = "Hi! I am a self-learning AlphaZero-style bot. Good luck and have fun!"
    goodbye: str = "Thanks for the game!"


@dataclass
class Config:
    seed: int = 1234
    paths: PathsCfg = field(default_factory=PathsCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    mcts: MCTSCfg = field(default_factory=MCTSCfg)
    selfplay: SelfPlayCfg = field(default_factory=SelfPlayCfg)
    train: TrainCfg = field(default_factory=TrainCfg)
    arena: ArenaCfg = field(default_factory=ArenaCfg)
    pretrain: PretrainCfg = field(default_factory=PretrainCfg)
    lichess: LichessCfg = field(default_factory=LichessCfg)

    @property
    def models_dir(self) -> Path:
        return Path(self.paths.models_dir)

    @property
    def data_dir(self) -> Path:
        return Path(self.paths.data_dir)

    @property
    def logs_dir(self) -> Path:
        return Path(self.paths.logs_dir)


def _merge(obj: Any, data: Dict[str, Any], prefix: str = "") -> Any:
    for key, value in (data or {}).items():
        if not hasattr(obj, key):
            raise ValueError(f"Unknown config key: {prefix}{key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, prefix=f"{prefix}{key}.")
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | os.PathLike | None = None) -> Config:
    """Load YAML on top of the defaults. A missing file simply yields the defaults."""
    cfg = Config()
    path = Path(path or os.environ.get("BOT_CONFIG", "config.yaml"))
    if path.exists():
        with open(path, "r", encoding="utf-8") as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    else:
        log.warning("Config file %s not found - using built-in defaults", path)
    for d in (cfg.models_dir, cfg.data_dir / "replay", cfg.data_dir / "pgn", cfg.logs_dir):
        d.mkdir(parents=True, exist_ok=True)
    return cfg
