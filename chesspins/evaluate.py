"""Score the final checkpoints on the held-out test set and the blocked-line probe.

    python -m chesspins.evaluate --config configs/full.json

Writes one row of raw predictions per pair, so every later number comes from saved files. Logits
keep 9 significant digits, enough to restore each 32-bit value and its sign exactly.
"""

import argparse
import csv
import json
from pathlib import Path

import torch

from chesspins import data
from chesspins.model import PinTransformer
from chesspins.train import as_torch, predict, run_name


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    results = Path(cfg["results_dir"])
    weight = json.loads((results / "selection.json").read_text())["selected"]
    test, probe = (data.load(cfg["data_dir"], s) for s in ("test", "probe"))
    test_t, probe_t = as_torch(test), as_torch(probe, halves=("illegal",))
    probe_row = {p["id"]: i for i, p in enumerate(probe)}
    out = results / "predictions"
    out.mkdir(parents=True, exist_ok=True)
    for budget in cfg["budgets"]:
        for w in (0.0, weight):
            for seed in cfg["seeds"]:
                name = run_name(budget, w, seed)
                model = PinTransformer(**cfg["model"])
                state = torch.load(results / "checkpoints" / f"{name}.pt", weights_only=True)
                model.load_state_dict(state)
                logits, after = predict(model, test_t)
                probe_logits, _ = predict(model, probe_t)
                right = after == test_t["after"]
                changed = test_t["board"] != test_t["after"]
                with open(out / f"{name}.csv", "w", newline="") as f:
                    writer = csv.writer(f, lineterminator="\n")
                    writer.writerow(["id", "logit_illegal", "logit_legal", "board_exact_illegal",
                                     "board_exact_legal", "changed_right", "logit_blocked"])
                    for i, p in enumerate(test):
                        j = probe_row.get(p["id"])
                        writer.writerow([
                            p["id"], f"{logits[i, 0]:.9g}", f"{logits[i, 1]:.9g}",
                            int(right[i, 0].all()), int(right[i, 1].all()),
                            int(right[i][changed[i]].sum()),
                            "" if j is None else f"{probe_logits[j, 0]:.9g}",
                        ])
                print(f"evaluated {name}", flush=True)


if __name__ == "__main__":
    main()
