"""Run the whole study: data, shortcut probes, weight selection, final grid, test evaluation.

    python -m chesspins.run_all --config configs/smoke.json --jobs 2
    python -m chesspins.run_all --config configs/full.json --jobs 4

Finished runs are skipped, so an interrupted study can be restarted with the same command.
"""

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from chesspins.train import run_name


def launch(config: str, results: Path, budget: int, weight: float, seed: int) -> None:
    name = run_name(budget, weight, seed)
    if (results / "runs" / f"{name}.json").exists():
        print(f"skip {name}: already finished", flush=True)
        return
    log = results / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "chesspins.train", "--config", config, "--budget", str(budget),
           "--weight", str(weight), "--seed", str(seed)]
    t0 = time.time()
    with open(log, "a") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    print(f"{name}: exit {code} after {time.time() - t0:.0f}s", flush=True)
    if code:
        raise SystemExit(f"{name} failed, see {log}")


def select_weight(results: Path, cfg: dict) -> float:
    """Pick the auxiliary weight by mean validation pair accuracy over the tuning seeds.

    The tuning seeds are not used in the final comparison.
    """
    budget = max(cfg["budgets"])
    scores = {}
    for w in cfg["aux_weights"]:
        paths = [results / "runs" / f"{run_name(budget, w, s)}.json" for s in cfg["tune_seeds"]]
        scores[w] = [json.loads(p.read_text())["best_val_pair_acc"] for p in paths]
    best = max(scores, key=lambda w: sum(scores[w]))
    out = {"val_pair_acc": {str(w): s for w, s in scores.items()}, "selected": best,
           "tune_seeds": cfg["tune_seeds"], "budget": budget}
    (results / "selection.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"selected auxiliary weight {best} from {scores}", flush=True)
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    results = Path(cfg["results_dir"])

    def step(module: str) -> None:
        cmd = [sys.executable, "-m", f"chesspins.{module}", "--config", args.config]
        subprocess.run(cmd, check=True)

    def grid(runs) -> None:
        with ThreadPoolExecutor(args.jobs) as pool:
            list(pool.map(lambda r: launch(args.config, results, *r), runs))

    step("data")
    step("shortcuts")
    grid([(max(cfg["budgets"]), w, s) for s in cfg["tune_seeds"] for w in cfg["aux_weights"]])
    weight = select_weight(results, cfg)
    grid([(b, w, s) for s in cfg["seeds"] for b in cfg["budgets"] for w in (0.0, weight)])
    step("evaluate")
    step("analyze")


if __name__ == "__main__":
    main()
