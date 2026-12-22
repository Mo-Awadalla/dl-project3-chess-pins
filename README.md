# Pinned knights and auxiliary board-state supervision

NYU CS-GY 6953 Deep Learning, Project 3, Fall 2026. Mohamed Awadalla, working solo.

**Question.** Does an auxiliary loss that reconstructs the board help a tiny transformer tell when a
knight move exposes its own king?

The model sees a chess position just before the opponent moves, the opponent's move, and a candidate
knight move. It predicts whether the candidate is legal. The baseline trains on legality only. The
auxiliary model has the same network and inputs, plus a training loss that reconstructs the board
after the opponent's move. Neither model receives that board as an input.

The report is [`report/report.pdf`](report/report.pdf). The protocol fixed before the full run is
[`PROTOCOL.md`](PROTOCOL.md).

## Result

Test pair accuracy, where a pair counts only if both halves are right. Mean and standard deviation over
five seeds.

| Training pairs | Baseline | Auxiliary | Mean difference | Seeds with a gain |
|---|---|---|---|---|
| 2,000 | 67.6 ± 14.1 | 78.4 ± 4.2 | +10.8 | 3 of 5 |
| 8,000 | 77.8 ± 12.4 | 91.1 ± 4.1 | +13.3 | 5 of 5 |

The 95% intervals over seeds include zero at both budgets. The auxiliary model also made more errors on
the blocked-line probe: at 8,000 pairs it called 96.9% of legal moves illegal, against 83.9% for the
baseline. Both models fail when the pin line is blocked, a case the
training data never contains.

## Reproduce

Install [uv](https://docs.astral.sh/uv/). `uv sync` installs Python 3.12 and the exact versions in
`uv.lock` (PyTorch 2.6.0, python-chess 1.11.2, NumPy 2.2.1, Matplotlib 3.10.0).

```bash
uv sync

# Tests: generator invariants, label balance, split disjointness, determinism, matched training arms
uv run pytest

# Smoke run, about one minute: data, tuning, 8 tiny models, test scores, tables, figures
uv run python -m chesspins.run_all --config configs/smoke.json --jobs 2

# Rebuild every table and figure from the saved results. No training, no checkpoints.
uv run python -m chesspins.analyze --config configs/full.json

# Full study from scratch: move the saved results aside first, because finished runs are skipped
mv results/full results/full-original
uv run python -m chesspins.run_all --config configs/full.json --jobs 4

# Report (needs tectonic)
cd report && tectonic report.tex
```

A fresh full run may differ from the saved numbers in the last digits on other hardware, because
floating-point kernels differ. The data does not: `results/full/manifest.json` stores a SHA-256 hash
of every split, and the generator stops if regenerated data does not match an existing manifest.

## Files

| Path | Content |
|---|---|
| `chesspins/data.py` | Pair generator, python-chess checks, geometry split, blocked-line probe |
| `chesspins/geometry.py` | Board symmetries and canonical pin geometry |
| `chesspins/model.py` | Transformer and the two losses |
| `chesspins/train.py` | One training run, validation only |
| `chesspins/run_all.py` | Weight selection and the full grid |
| `chesspins/shortcuts.py` | Partial-input probes and hand-written rules |
| `chesspins/evaluate.py` | Test and probe predictions from checkpoints |
| `chesspins/analyze.py` | All tables, figures and intervals, from saved files |
| `configs/` | Smoke, pilot and full settings, with every seed |
| `results/full/manifest.json` | Split counts, hashes, and the geometry assigned to each split |
| `results/full/runs/`, `logs/` | Learning curves and raw logs per run |
| `results/full/predictions/` | Raw test logits per pair and run |
| `results/full/per_run.csv` | Test metrics per run |
| `results/pilot/` | Pilot runs used to set the update count and budgets |

Checkpoints and the training and validation positions are not committed. The generator rebuilds the
positions, and `run_all` rebuilds the checkpoints.

## Data

All positions are synthetic. The generator places pieces at random and python-chess checks each
position and move. **The starting positions are not verified to be reachable from the standard opening
position.** Each pair shares one starting board, one candidate move and one piece inventory. Only the
final square of the opponent's slider differs.

| Split | Pairs | Positions | Canonical geometries (rook + bishop) |
|---|---|---|---|
| Train | 8,000 | 16,000 | 50 + 30 |
| Train, small budget (nested) | 2,000 | 4,000 | 50 + 30 |
| Validation | 1,000 | 2,000 | 17 + 10 |
| Test | 2,000 | 4,000 | 17 + 10 |

A geometry is the (king, knight) square pair up to rotation and reflection. Each geometry belongs to
one split, so mirrored pins and pins that differ only in slider distance never cross splits.

## Hardware, runtime and model size

The 26 full runs took 85 minutes on the CPU of an Apple M1 Pro laptop with 16 GB of memory, with four
runs at a time and two threads each. One run took 8 to 16 minutes. No GPU was used. The model has
153,166 parameters.

## AI assistance

Claude, a coding LLM, wrote the code, ran the experiments and drafted the report under my direction. A
second LLM reviewed the code and a report draft. The report's contribution statement gives the details.
