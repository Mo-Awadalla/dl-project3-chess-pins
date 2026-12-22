"""Rebuild every table and figure from saved files. Needs no checkpoints and no training data.

    python -m chesspins.analyze --config configs/full.json

Reads   results/<name>/{manifest,selection,shortcuts}.json, runs/, predictions/, data/test.jsonl
Writes  results/<name>/{per_run,breakdown,geometry,hard_pairs}.csv, summary.json, tables/, figures/
"""

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "0")  # keep figure files byte-stable

import chess
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects
import matplotlib.pyplot as plt
import numpy as np

from chesspins import data
from chesspins.train import run_name

ARMS = ("baseline", "auxiliary")
COLORS = {"baseline": "#4C566A", "auxiliary": "#C2571A"}
METRICS = ("pair_acc", "acc", "false_legal", "false_illegal", "board_exact", "board_changed",
           "blocked_false_illegal")
GLYPH = {"K": "\u265a", "Q": "\u265b", "R": "\u265c", "B": "\u265d", "N": "\u265e", "P": "\u265f"}


def read_predictions(path: Path, ids: list[str]) -> dict[str, np.ndarray]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert [r["id"] for r in rows] == ids, f"{path} does not match the test split"
    def col(name):
        return np.array([float(r[name]) if r[name] else np.nan for r in rows])

    said_legal = np.stack([col("logit_illegal"), col("logit_legal")], 1) > 0
    blocked = col("logit_blocked")
    return {
        "false_legal": said_legal[:, 0].astype(float),
        "false_illegal": (~said_legal[:, 1]).astype(float),
        "pair_acc": (~said_legal[:, 0] & said_legal[:, 1]).astype(float),
        "acc": ((~said_legal[:, 0]).astype(float) + said_legal[:, 1]) / 2,
        "board_exact": (col("board_exact_illegal") + col("board_exact_legal")) / 2,
        "board_changed": col("changed_right") / 4,
        "blocked_false_illegal": np.where(np.isnan(blocked), np.nan, blocked <= 0),
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def group_bootstrap(diff: np.ndarray, groups: np.ndarray, families: np.ndarray, n=10_000):
    """95% interval for the mean pair-level difference, resampling whole geometries by family."""
    rng = np.random.default_rng(0)
    total, count = np.zeros(n), np.zeros(n)
    for family in np.unique(families):
        names = np.unique(groups[families == family])
        sums = np.array([diff[groups == g].sum() for g in names])
        sizes = np.array([(groups == g).sum() for g in names])
        pick = rng.integers(len(names), size=(n, len(names)))
        total += sums[pick].sum(1)
        count += sizes[pick].sum(1)
    return [float(x) for x in np.percentile(total / count, [2.5, 97.5])]


def draw_board(ax, fen: str, opp: str, cand: str, title: str, legal: bool) -> None:
    """Position after the opponent's move, with both moves as arrows."""
    board = data.after_opponent(fen, opp)
    ax.imshow(np.indices((8, 8)).sum(0) % 2, cmap=matplotlib.colors.ListedColormap(
        ["#B9C6CF", "#EEF1F3"]), origin="lower", extent=(-0.5, 7.5, -0.5, 7.5))
    for s, piece in board.piece_map().items():
        ax.text(s % 8, s // 8 - 0.04, GLYPH[piece.symbol().upper()], ha="center", va="center",
                fontsize=17, family="DejaVu Sans", color="white" if piece.color else "#1B1F24",
                path_effects=[matplotlib.patheffects.withStroke(
                    linewidth=1.3, foreground="#1B1F24" if piece.color else "white")])
    for move, color in ((opp, "#1F6FB2"), (cand, "#2E7D32" if legal else "#B3261E")):
        m = chess.Move.from_uci(move)
        ax.annotate("", (m.to_square % 8, m.to_square // 8),
                    (m.from_square % 8, m.from_square // 8),
                    arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2, "alpha": 0.8})
    ax.set_xticks(range(8), "abcdefgh", fontsize=7)
    ax.set_yticks(range(8), range(1, 9), fontsize=7)
    ax.tick_params(length=0)
    ax.set_title(title, fontsize=9)


def draw_pairs(pairs, titles, path: Path) -> None:
    fig, axes = plt.subplots(
        len(pairs), 2, figsize=(6.2, 3.15 * len(pairs)), squeeze=False, layout="constrained"
    )
    for row, p, title in zip(axes, pairs, titles, strict=True):
        for ax, half in zip(row, ("illegal", "legal"), strict=True):
            opp = p[f"opp_{half}"]
            text = f"{title}{half}: opponent {opp}, candidate {p['cand']}"
            draw_board(ax, p["start_fen"], opp, p["cand"], text, half == "legal")
    save(fig, path)


def save(fig, path: Path) -> None:
    fig.savefig(path, metadata={"CreationDate": None})
    plt.close(fig)


def seed_interval(diff: np.ndarray) -> list[float]:
    """95% t interval for the mean paired difference over training seeds."""
    t975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 9: 2.262}[len(diff) - 1]
    half = t975 * diff.std(ddof=1) / np.sqrt(len(diff))
    return [float(diff.mean() - half), float(diff.mean() + half)]


def signed(x: float) -> str:
    return f"${100 * x:+.1f}$"


def interval(ci: list[float]) -> str:
    return f"[{signed(ci[0])}, {signed(ci[1])}]"


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def mean_sd(x) -> str:
    return f"{100 * np.mean(x):.1f} $\\pm$ {100 * np.std(x, ddof=1):.1f}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    res = Path(cfg["results_dir"])
    for folder in ("tables", "figures"):
        (res / folder).mkdir(parents=True, exist_ok=True)
    manifest, selection, shortcuts = (
        json.loads((res / f"{n}.json").read_text()) for n in ("manifest", "selection", "shortcuts")
    )
    test = data.load(cfg["data_dir"], "test")
    assert data.digest(test) == manifest["splits"]["test"]["sha256"], "test split changed"
    ids = [p["id"] for p in test]
    weights = dict(zip(ARMS, (0.0, selection["selected"]), strict=True))
    budgets, seeds = cfg["budgets"], cfg["seeds"]

    pred, runs, per_run = {}, {}, []
    for b in budgets:
        for arm in ARMS:
            for s in seeds:
                name = run_name(b, weights[arm], s)
                pred[b, arm, s] = read_predictions(res / "predictions" / f"{name}.csv", ids)
                run = runs[b, arm, s] = json.loads((res / "runs" / f"{name}.json").read_text())
                per_run.append({
                    "budget_pairs": b, "arm": arm, "aux_weight": weights[arm], "seed": s,
                    **{m: round(float(np.nanmean(pred[b, arm, s][m])), 5) for m in METRICS},
                    "best_step": run["best_step"], "val_pair_acc": round(run["best_val_pair_acc"], 5),
                    "seconds": run["seconds"], "init_sha": run["init_sha"],
                    "batch_sha": run["batch_sha"],
                })
            for s in seeds:
                a, c = runs[b, "baseline", s], runs.get((b, "auxiliary", s))
                if c:
                    assert (a["init_sha"], a["batch_sha"]) == (c["init_sha"], c["batch_sha"])
    write_csv(res / "per_run.csv", per_run)

    def per_seed(b, arm, metric, mask=slice(None)):
        return np.array([np.nanmean(pred[b, arm, s][metric][mask]) for s in seeds])

    groups = np.array([p["group"] for p in test])
    families = np.array([p["family"] for p in test])
    summary = {"aux_weight": weights["auxiliary"], "params": runs[budgets[0], ARMS[0], seeds[0]]["params"],
               "test_pairs": len(test), "seeds": seeds, "comparisons": {}}
    for b in budgets:
        out = {}
        for m in METRICS:
            base, aux = (per_seed(b, arm, m) for arm in ARMS)
            pair_diff = np.mean([pred[b, "auxiliary", s][m] - pred[b, "baseline", s][m] for s in seeds], 0)
            ok = ~np.isnan(pair_diff)
            out[m] = {
                "baseline_mean": base.mean(), "baseline_sd": base.std(ddof=1),
                "auxiliary_mean": aux.mean(), "auxiliary_sd": aux.std(ddof=1),
                "diff_mean": (aux - base).mean(), "diff_sd": (aux - base).std(ddof=1),
                "diff_per_seed": (aux - base).tolist(),
                "diff_ci95_seed_t": seed_interval(aux - base),
                "diff_ci95_geometry_bootstrap": group_bootstrap(pair_diff[ok], groups[ok], families[ok]),
            }
        summary["comparisons"][str(b)] = out
    # Does the auxiliary gain change with the budget? Paired by seed.
    gains = [np.array(summary["comparisons"][str(b)]["pair_acc"]["diff_per_seed"]) for b in budgets]
    contrast = gains[-1] - gains[0]
    summary["gain_change_large_minus_small_budget"] = {
        "per_seed": contrast.tolist(), "mean": contrast.mean(), "ci95_seed_t": seed_interval(contrast)
    }
    total = sum(r["seconds"] for r in per_run)
    summary["final_grid_summed_run_hours"] = total / 3600
    summary["mean_run_minutes"] = total / 60 / len(per_run)

    # Breakdowns
    bins = {"family": families}
    for key in ("legal_kind", "start_pinned", "king_knight_dist", "knight_slider_dist"):
        bins[key] = np.array([str(p[key]) for p in test])
    breakdown = []
    for key, values in bins.items():
        for fam in ("all", "rook", "bishop") if key != "family" else ("all",):
            for v in np.unique(values):
                mask = (values == v) & ((families == fam) | (fam == "all"))
                if mask.any():
                    row = {"family": fam, "factor": key, "value": v, "pairs": int(mask.sum())}
                    for b in budgets:
                        for arm in ARMS:
                            for m in ("pair_acc", "false_legal", "false_illegal"):
                                row[f"{m}_{arm}_{b}"] = round(per_seed(b, arm, m, mask).mean(), 4)
                    breakdown.append(row)
    write_csv(res / "breakdown.csv", breakdown)
    geometry = []
    for g in np.unique(groups):
        mask = groups == g
        geometry.append({"group": g, "pairs": int(mask.sum()), **{
            f"pair_acc_{arm}_{b}": round(per_seed(b, arm, "pair_acc", mask).mean(), 4)
            for b in budgets for arm in ARMS}})
    big = max(budgets)
    geometry.sort(key=lambda r: r[f"pair_acc_baseline_{big}"] + r[f"pair_acc_auxiliary_{big}"])
    write_csv(res / "geometry.csv", geometry)

    # Pairs that fail most often at the larger budget
    wrong = {arm: sum(1 - pred[big, arm, s]["pair_acc"] for s in seeds) for arm in ARMS}
    fl = sum(pred[big, arm, s]["false_legal"] for arm in ARMS for s in seeds)
    order = np.argsort(-(wrong["baseline"] + wrong["auxiliary"]), kind="stable")
    hard = [{**{k: test[i][k] for k in ("id", "group", "start_fen", "cand", "opp_illegal", "opp_legal",
                                       "legal_kind", "start_pinned", "king_knight_dist",
                                       "knight_slider_dist")},
             "baseline_failures": int(wrong["baseline"][i]),
             "auxiliary_failures": int(wrong["auxiliary"][i]), "false_legal_runs": int(fl[i])}
            for i in order if wrong["baseline"][i] + wrong["auxiliary"][i] > 0]
    n_runs = len(seeds) * 2
    failures = wrong["baseline"] + wrong["auxiliary"]
    summary["failures_large_budget"] = {
        "runs": n_runs, "never_failed": int((failures == 0).sum()),
        "failed_by_all": int((failures == n_runs).sum()),
        "failed_by_half_or_more": int((failures >= n_runs / 2).sum()),
    }
    write_csv(res / "hard_pairs.csv", hard or [{"id": ""}])
    (res / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

    # LaTeX tables
    names = {"pair_acc": "Pair accuracy", "acc": "Accuracy", "false_legal": "False-legal rate",
             "false_illegal": "False-illegal rate",
             "blocked_false_illegal": "Blocked line called illegal"}
    lines = []
    for b in budgets:
        for m, name in names.items():
            c = summary["comparisons"][str(b)][m]
            lines.append(f"{b:,} & {name} & {pct(c['baseline_mean'])} & {pct(c['auxiliary_mean'])} & "
                         f"{signed(c['diff_mean'])} & {interval(c['diff_ci95_geometry_bootstrap'])} & "
                         f"{interval(c['diff_ci95_seed_t'])} \\\\")
        lines.append(r"\midrule" if b != budgets[-1] else r"\bottomrule")
    (res / "tables" / "differences.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for b in budgets:
        for arm in ARMS:
            cells = [mean_sd(per_seed(b, arm, m)) for m in
                     ("pair_acc", "acc", "false_legal", "false_illegal")]
            lines.append(f"{b:,} & {arm} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule" if b != budgets[-1] else r"\bottomrule")
    (res / "tables" / "main.tex").write_text("\n".join(lines) + "\n")
    lines = []
    for s in seeds:
        cells = []
        for b in budgets:
            x, y = (float(per_seed(b, arm, "pair_acc")[seeds.index(s)]) for arm in ARMS)
            cells += [pct(x), pct(y), f"{100 * (y - x):+.1f}"]
        lines.append(f"{s} & " + " & ".join(cells) + r" \\")
    (res / "tables" / "seeds.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    lines = [f"{n.replace('rule: ', 'Rule: ').capitalize()} & {pct(np.mean(v['acc']))} & "
             f"{pct(np.mean(v['pair_acc']))} \\\\" for n, v in shortcuts.items()]
    (res / "tables" / "shortcuts.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")
    label = {"family": "Pin family", "legal_kind": "Legal half", "start_pinned": "Pinned at start",
             "king_knight_dist": "King to knight", "knight_slider_dist": "Knight to slider"}
    lines = []
    for r in breakdown:
        if r["family"] == "all":
            cells = [pct(r[f"pair_acc_{arm}_{b}"]) for b in budgets for arm in ARMS]
            lines.append(f"{label[r['factor']]}: {r['value'].lower()} & {r['pairs']} & "
                         + " & ".join(cells) + r" \\")
    (res / "tables" / "breakdown.tex").write_text("\n".join(lines) + "\n\\bottomrule\n")

    # Figures
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(
        1, len(budgets), figsize=(6.4, 2.7), sharey=True, layout="constrained"
    )
    for ax, b in zip(axes, budgets, strict=True):
        for arm in ARMS:
            curves = np.array([[r["val_pair_acc"] for r in runs[b, arm, s]["curve"]] for s in seeds])
            steps = [r["step"] for r in runs[b, arm, seeds[0]]["curve"]]
            ax.plot(steps, 100 * curves.T, color=COLORS[arm], alpha=0.25, lw=0.8)
            ax.plot(steps, 100 * curves.mean(0), color=COLORS[arm], lw=2, label=arm)
        ax.set_title(f"{b:,} training pairs", fontsize=9)
        ax.set_xlabel("update")
    axes[0].set_ylabel("validation pair accuracy (%)")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, ncols=2, loc="outside upper center")
    save(fig, res / "figures" / "curves.pdf")

    fig, axes = plt.subplots(1, 3, figsize=(6.4, 2.7), layout="constrained")
    for ax, (m, title) in zip(axes, (("pair_acc", "pair accuracy (%)"),
                                     ("false_legal", "false-legal rate (%)"),
                                     ("blocked_false_illegal", "blocked line called illegal (%)")),
                              strict=True):
        for i, b in enumerate(budgets):
            both = np.array([per_seed(b, arm, m) for arm in ARMS]) * 100
            ax.plot([i - 0.15, i + 0.15], both, color="#B0B6BF", lw=0.8, zorder=1)
            for x, arm, y in zip((i - 0.15, i + 0.15), ARMS, both, strict=True):
                ax.scatter([x] * len(y), y, s=16, color=COLORS[arm], zorder=2,
                           label=arm if i == 0 else None)
        ax.set_xticks(range(len(budgets)), [f"{b:,}" for b in budgets])
        ax.set_xlim(-0.5, len(budgets) - 0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("training pairs")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, frameon=False, ncols=2, loc="outside upper center")
    save(fig, res / "figures" / "test.pdf")

    example = next(p for p in test if p["family"] == "bishop" and p["legal_kind"] == "attack")
    draw_pairs([example], [""], res / "figures" / "example.pdf")
    if hard:
        by_id = {p["id"]: p for p in test}
        draw_pairs([by_id[hard[0]["id"]]], [""], res / "figures" / "failure.pdf")

    for b in budgets:
        for m in ("pair_acc", "false_legal", "blocked_false_illegal"):
            c = summary["comparisons"][str(b)][m]
            lo, hi = c["diff_ci95_geometry_bootstrap"]
            print(f"{b:>6} {m:22s} baseline {pct(c['baseline_mean'])}  auxiliary "
                  f"{pct(c['auxiliary_mean'])}  diff {100 * c['diff_mean']:+.1f} "
                  f"[{100 * lo:+.1f}, {100 * hi:+.1f}]")


if __name__ == "__main__":
    main()
