#!/usr/bin/env python3
"""Command line entry point.

  python main.py init                       create a random-weights models/best.pt (only if none exists)
  python main.py pretrain --mode heuristic  bootstrap the network without any download
  python main.py pretrain --mode pgn --pgn games.pgn.zst
  python main.py train                      self-play workers + training loop (runs forever)
  python main.py selfplay                   self-play workers only (extra machines sharing models/ and data/)
  python main.py bot                        play on Lichess (needs LICHESS_TOKEN)
  python main.py upgrade                    one-time, irreversible upgrade of a fresh account to a BOT account
  python main.py selfcheck                  play the current best model against a random mover
"""
from __future__ import annotations

import argparse
import os
import sys


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="main.py", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=os.environ.get("BOT_CONFIG", "config.yaml"), help="path to config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    pp = sub.add_parser("pretrain")
    pp.add_argument("--mode", choices=["heuristic", "pgn"], default="heuristic")
    pp.add_argument("--pgn", help="PGN file (.pgn, .pgn.zst, .pgn.bz2, .pgn.gz, .zip) for --mode pgn")
    pp.add_argument("--games", type=int, help="heuristic mode: number of games")
    pp.add_argument("--workers", type=int, help="heuristic mode: parallel processes")
    pp.add_argument("--epochs", type=int)
    pp.add_argument("--min-elo", type=int, help="pgn mode: minimum rating of BOTH players")
    pp.add_argument("--max-positions", type=int, help="pgn mode: stop after this many positions")
    pp.add_argument("--force", action="store_true", help="overwrite an existing models/best.pt")
    sub.add_parser("train")
    sub.add_parser("selfplay")
    sub.add_parser("bot")
    sub.add_parser("upgrade")
    sc = sub.add_parser("selfcheck")
    sc.add_argument("--games", type=int, default=6)
    sc.add_argument("--simulations", type=int, default=64)
    return p


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    from src.config import load_config
    from src.utils import setup_logging

    cfg = load_config(args.config)

    if args.cmd == "init":
        setup_logging("init", cfg.logs_dir)
        from src.checkpoint import CheckpointManager

        CheckpointManager(cfg.models_dir).ensure_initial_best(cfg.model)
    elif args.cmd == "pretrain":
        setup_logging("pretrain", cfg.logs_dir)
        from src.pretrain import run_pretrain

        run_pretrain(cfg, args.mode, pgn=args.pgn, games=args.games, epochs=args.epochs, workers=args.workers,
                     min_elo=args.min_elo, max_positions=args.max_positions, force=args.force)
    elif args.cmd in ("train", "selfplay"):
        from src.trainer import main_train

        main_train(cfg, with_training=args.cmd == "train")
    elif args.cmd == "bot":
        from src.lichess_bot import main_bot

        main_bot(cfg)
    elif args.cmd == "upgrade":
        setup_logging("upgrade", cfg.logs_dir)
        from src.lichess_bot import upgrade_account

        upgrade_account()
    elif args.cmd == "selfcheck":
        setup_logging("selfcheck", cfg.logs_dir)
        import logging

        from src.checkpoint import CheckpointManager
        from src.trainer import play_vs_random

        ev = CheckpointManager(cfg.models_dir).load_best_evaluator("cpu")
        score, w, d, l = play_vs_random(ev, args.games, args.simulations, cfg.mcts, seed=cfg.seed)
        logging.getLogger("selfcheck").info("best model v%d vs random mover: +%d =%d -%d (score %.2f)", ev.version, w, d, l, score)
        sys.exit(0 if score >= 0.75 else 1)


if __name__ == "__main__":
    main()
