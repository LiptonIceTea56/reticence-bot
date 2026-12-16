# Self-learning Lichess chess bot (AlphaZero-style)

A PyTorch policy/value network + neural-guided MCTS that plays on Lichess through the Bot API, keeps
generating self-play games in the background, **and learns from the games it plays on Lichess**.

```
                 ┌──────────────── models/best.pt ────────────────┐  (atomic file, hot-reloaded)
                 │                                                 │
   ┌─────────────▼─────────────┐                        ┌──────────┴───────────┐
   │ self-play workers (CPU) xN │                        │  trainer (CPU / GPU)  │
   │ MCTS + current best model  │── data/replay/         │  replay buffer        │
   └────────────────────────────┘   selfplay_*.npz ─────►│  SGD on (state, π, z) │
   ┌────────────────────────────┐                        │  arena: candidate vs  │
   │ Lichess bot (berserk)      │── data/replay/         │  best → promote       │
   │ challenges, clocks, MCTS   │   live_*.npz  ────────►│  (≥ 55 % score)       │
   └────────────────────────────┘   + data/pgn/*.pgn     └───────────────────────┘
```

## Layout

```
lichess-rl-bot/
├── main.py                 CLI: init | pretrain | train | selfplay | bot | upgrade | selfcheck
├── config.yaml             all tunables (unknown keys are rejected)
├── requirements.txt
├── Dockerfile / docker-compose.yml / .env.example
├── src/
│   ├── config.py           typed config (dataclasses) + YAML loader
│   ├── board_encoder.py    board → 22×8×8 planes, 8×8×73 move indexing, bit-packing
│   ├── model.py            ResNet (64ch × 6 blocks, ~0.5 M params) + policy / W-D-L heads, thread-safe evaluator
│   ├── mcts.py             PUCT MCTS, virtual-loss batching, tree reuse, time limits
│   ├── replay.py           atomic game shards + in-memory replay buffer
│   ├── checkpoint.py       latest.pt / best.pt / periodic checkpoints, hot-reload helper
│   ├── trainer.py          self-play workers, training loop, arena gating, promotion
│   ├── pretrain.py         heuristic bootstrap and PGN imitation
│   └── lichess_bot.py      Bot API client (events, games, clocks, live-game learning)
├── tests/                  12 tests incl. a full game against a mock Lichess HTTP server
├── models/  data/  logs/   persistent state (mounted as Docker volumes)
```

## Setup guide

### 1. Install

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt
pytest -q                                                            # optional, ~10 s
```

### 2. Create the Lichess BOT account and token

1. Register a **brand-new** Lichess account (e.g. `MyChessBot`). It must have **played zero games**;
   upgrading to BOT is **irreversible** and a BOT can no longer play from the website.
2. Create a token at <https://lichess.org/account/oauth/token/create> with the scope
   **"Play games with the bot API" (`bot:play`)**. Copy it (`lip_...`) – it is shown once.
3. Export it (never put it in `config.yaml` or git):
   ```bash
   export LICHESS_TOKEN=lip_xxxxxxxxxxxxxxxx          # Docker: copy .env.example to .env and edit
   ```
4. Upgrade the account once: `python main.py upgrade`
   (equivalent: `curl -d '' https://lichess.org/api/bot/account/upgrade -H "Authorization: Bearer $LICHESS_TOKEN"`).

### 3. Pre-train so it does not start from random play

Without a model, the bot starts from random weights (it still plays legal chess, just badly). Pick one:

```bash
# A) no download, ~10-15 min on 2 cores: material-guided self-bootstrap (teaches "don't hang pieces")
python main.py pretrain --mode heuristic --games 300 --workers 2

# B) recommended for natural play: imitate strong humans from the Lichess open database
#    https://database.lichess.org  (monthly .pgn.zst; streaming - you can stop early with --max-positions)
python main.py pretrain --mode pgn --pgn lichess_db_standard_rated_2024-05.pgn.zst \
       --min-elo 2200 --max-positions 300000 --epochs 6
#    (an "elite" PGN collection, .zip, works too)

python main.py selfcheck        # best model vs a random mover - expect a score of 1.00
```

`pretrain` refuses to overwrite an existing `models/best.pt` unless you pass `--force`. A and B can be chained:
run B, then let `train` (below) continue with self-play reinforcement.

### 4. Run

```bash
python main.py train     # terminal 1: self-play + training + arena promotion (runs forever, Ctrl-C = graceful)
python main.py bot       # terminal 2: connects to Lichess, accepts challenges, plays, learns from games
```

Challenge your bot from another account (or challenge other bots at <https://lichess.org/player/bots>).
Defaults accept standard blitz / rapid / classical, 3-30 min initial time, ≤ 30 s increment, rated or casual, one game at a time
(`lichess:` section of `config.yaml`).

### 5. Docker / VPS

```bash
cp .env.example .env && nano .env                       # LICHESS_TOKEN=...
docker compose build
docker compose --profile tools run --rm pretrain        # one-off heuristic bootstrap
# or imitate human games (put the file in ./data first):
# docker compose --profile tools run --rm pretrain pretrain --mode pgn --pgn /app/data/games.pgn.zst
docker compose up -d trainer bot
docker compose logs -f bot
```

`models/`, `data/`, `logs/` are bind-mounted, so progress survives restarts and re-deploys.
GPU: build with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124` and enable the commented
`deploy:` block for `trainer`; set `train.device: auto`. Only the trainer needs the GPU; the bot stays on CPU.

## How it learns

* **Self-play**: workers play the current `best.pt` against itself with Dirichlet root noise and temperature sampling for the first
  24 plies. Each position stores `(planes, MCTS visit distribution π, outcome z)`. Games longer than `max_plies` are adjudicated by material.
* **Live games**: after every finished Lichess game the bot stores *its own* positions with the MCTS π it actually computed and the real
  result, plus the opponent's turns as **value-only** samples. Aborts, flag/timeouts and cheat-resolutions are skipped
  (`learn_statuses`), because those results say little about the position. Each training batch draws `live_fraction` (25 %) from this pool.
* **Training**: loss = cross-entropy(π) + cross-entropy(win/draw/loss). `max_sample_reuse` stops the trainer from over-fitting a
  small buffer when self-play is slower than training.
* **Gating**: every `arena.every_cycles` cycles the candidate plays `arena.games` games against `best.pt`; it is promoted
  (version +1, atomic write of `models/best.pt`, metadata in `models/best.json`) only with a score ≥ `promote_threshold`.
  Workers and the bot notice the new file and hot-reload it without restarting.
* **Checkpoints**: `latest.pt` (weights + optimizer, resume point) every cycle, `checkpoints/ckpt_*.pt` every 2000 steps (last 5 kept),
  `best.pt` on promotion. SIGINT/SIGTERM trigger a final save.

## Concurrency & safety

* Processes communicate only through **immutable, atomically written files** (temp file + `os.replace`) - no shared mutable state.
* Within the bot, one `NNEvaluator` is shared by all game threads behind a lock (forward passes and weight reloads never overlap);
  each game owns its MCTS tree and board copies.
* A file lock prevents two trainers on the same `models/` directory; `best.pt` creation is lock-protected.
* Network failures: event and game streams reconnect with exponential back-off, HTTP 429 sleeps 60 s, a crashed search falls back to a
  random legal move rather than flagging, and moves are retried. Time per move = `time_left / moves_to_go + 0.8·increment`, capped at
  15 % of the remaining clock and always leaving `move_overhead_ms` for lag.

## Tuning notes

* **Speed**: ≈1100 MCTS simulations/s on one CPU thread (64×6 net) → 800 simulations ≈ 0.7 s. Raise `lichess.max_simulations`
  for stronger play when time allows; the clock logic stops earlier by itself.
* **CPU sharing**: keep `selfplay.workers + 1 (trainer) + bot threads ≤ cores`. Self-play workers run at lower priority (`nice`).
* **Bigger net** (GPU): `model.channels: 128`, `blocks: 10`; a new architecture needs a new `models/` directory (or `pretrain --force`).
* **Realistic expectations**: a 0.5 M-parameter net trained on a laptop/VPS reaches casual club level, not engine level. Strength comes from
  (a) the PGN pre-training, (b) days of self-play, (c) the live games. Check progress in `logs/trainer.log` (`Arena: ... score=`) and `models/best.json`.

## Limitations

Standard chess only (no Chess960/variants – they are declined), no opening book, no endgame tablebases, no pondering, draw offers are ignored.
Only one process may hold a Lichess event stream per account/token - do not run two bots with the same token.
