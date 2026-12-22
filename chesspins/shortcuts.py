"""How far do partial inputs get? Fit simple probes on training pairs, score them on test pairs.

    python -m chesspins.shortcuts --config configs/full.json
"""

import argparse
import json
from pathlib import Path

import chess
import numpy as np
import torch

from chesspins import data
from chesspins.geometry import between


def one_hot(*columns) -> torch.Tensor:
    return torch.cat([torch.eye(64)[torch.from_numpy(c.reshape(-1))] for c in columns], dim=1)


def views(pairs: list[dict]) -> dict[str, torch.Tensor]:
    t = data.tensors(pairs)
    m = t["moves"]
    family = np.array([[p["family"] == "rook"] * 2 for p in pairs]).reshape(-1, 1)
    is_rook = torch.from_numpy(family).float()
    final = one_hot(m[..., 1])
    return {
        "candidate move only": one_hot(m[..., 2], m[..., 3]),
        "slider final square only": final,
        "slider final square + piece type": torch.cat([final * is_rook, final * (1 - is_rook)], 1),
        "opponent move (from, to)": one_hot(m[..., 0], m[..., 1]),
        "both moves, no board": one_hot(*(m[..., i] for i in range(4))),
    }


def fit_mlp(x, y, seed: int, steps: int = 1500):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.1)
    for _ in range(steps):
        i = torch.randint(0, len(x), (256,))
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(x[i]).squeeze(1), y[i])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def alignment_rule(p: dict, half: str) -> bool:
    """Say illegal when the slider's final square is on the king-knight line, behind the knight.

    The rule ignores blockers. It is hand-written and reads the king's square from the board.
    """
    start = chess.Board(p["start_fen"])
    king, knight = start.king(not start.turn), chess.parse_square(p["cand"][:2])
    return knight not in between(king, chess.parse_square(p[f"opp_{half}"][2:]))


def attack_rule(p: dict, half: str) -> bool:
    """Say illegal when the moved slider attacks the knight. Ignores the king."""
    board = data.after_opponent(p["start_fen"], p[f"opp_{half}"])
    knight, slider = chess.parse_square(p["cand"][:2]), chess.parse_square(p[f"opp_{half}"][2:])
    return knight not in board.attacks(slider)


def score(said_legal: np.ndarray) -> dict:
    correct = said_legal == np.array([False, True])
    return {"acc": float(correct.mean()), "pair_acc": float(correct.all(1).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    torch.set_num_threads(cfg["threads"])
    train, test = (data.load(cfg["data_dir"], s) for s in ("train", "test"))
    y = torch.tensor([0.0, 1.0]).repeat(len(train))
    out = {}
    test_views = views(test)
    for name, x in views(train).items():
        runs = []
        for seed in range(3):
            net = fit_mlp(x, y, seed)
            with torch.no_grad():
                runs.append(score((net(test_views[name]).squeeze(1) > 0).view(-1, 2).numpy()))
        out[name] = {k: [r[k] for r in runs] for k in runs[0]}
    halves = ("illegal", "legal")
    for name, rule in (("rule: slider attacks knight", attack_rule),
                       ("rule: slider aligned behind knight", alignment_rule)):
        s = score(np.array([[rule(p, h) for h in halves] for p in test]))
        out[name] = {k: [v] for k, v in s.items()}
    path = Path(cfg["results_dir"]) / "shortcuts.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    for name, s in out.items():
        print(f"{name:38s} acc {np.mean(s['acc']):.3f}  pair {np.mean(s['pair_acc']):.3f}")


if __name__ == "__main__":
    main()
