"""Train one model. Touches the training and validation splits only.

    python -m chesspins.train --config configs/full.json --budget 2000 --weight 0 --seed 0
"""

import argparse
import copy
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import torch

from chesspins import data
from chesspins.model import PinTransformer, losses


def run_name(budget: int, weight: float, seed: int) -> str:
    return f"n{budget}_w{weight:g}_s{seed}"


def as_torch(pairs, **kw):
    return {k: torch.from_numpy(v) for k, v in data.tensors(pairs, **kw).items()}


def batch_schedule(n_pairs: int, steps: int, batch_pairs: int, seed: int) -> torch.Tensor:
    """(steps, batch_pairs) pair indices: concatenated epoch permutations, fixed by the seed."""
    g = torch.Generator().manual_seed(10_000 + seed)
    epochs = math.ceil(steps * batch_pairs / n_pairs)
    order = torch.cat([torch.randperm(n_pairs, generator=g) for _ in range(epochs)])
    return order[: steps * batch_pairs].view(steps, batch_pairs)


def state_hash(model) -> str:
    h = hashlib.sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode() + value.numpy().tobytes())
    return h.hexdigest()[:16]


@torch.no_grad()
def predict(model, t, batch: int = 512):
    """Legality logits (pairs, halves) and argmax board (pairs, halves, 64)."""
    model.eval()
    n, h = t["label"].shape
    board, moves = t["board"].flatten(0, 1), t["moves"].flatten(0, 1)
    legal, after = [], []
    for i in range(0, n * h, batch):
        a, b = model(board[i : i + batch], moves[i : i + batch])
        legal.append(a)
        after.append(b.argmax(-1))
    model.train()
    return torch.cat(legal).view(n, h), torch.cat(after).view(n, h, 64)


def metrics(logits, after_pred, t) -> dict:
    """Column 0 is the illegal (pinned) half, column 1 the legal half. Threshold: logit > 0."""
    said_legal = logits > 0
    correct = said_legal == t["label"].bool()
    changed = t["board"] != t["after"]
    right = after_pred == t["after"]
    return {
        "pair_acc": correct.all(1).float().mean().item(),
        "acc": correct.float().mean().item(),
        "false_legal": said_legal[:, 0].float().mean().item(),
        "false_illegal": (~said_legal[:, 1]).float().mean().item(),
        "board_exact": right.all(-1).float().mean().item(),
        "board_changed": right[changed].float().mean().item(),
    }


def lr_at(step: int, cfg: dict) -> float:
    warm = min(1.0, (step + 1) / cfg["warmup"])
    return cfg["lr"] * warm * 0.5 * (1 + math.cos(math.pi * step / cfg["steps"]))


def train(cfg: dict, budget: int, weight: float, seed: int, log=print) -> tuple[dict, dict]:
    """Return the run record and the state dict of the best validation checkpoint."""
    torch.set_num_threads(cfg["threads"])
    torch.manual_seed(seed)
    model = PinTransformer(**cfg["model"])
    train_t = as_torch(data.load(cfg["data_dir"], "train")[:budget])
    val_t = as_torch(data.load(cfg["data_dir"], "val"))
    schedule = batch_schedule(budget, cfg["steps"], cfg["batch_pairs"], seed)
    record = {
        "budget": budget,
        "weight": weight,
        "seed": seed,
        "params": sum(p.numel() for p in model.parameters()),
        "init_sha": state_hash(model),
        "batch_sha": hashlib.sha256(schedule.numpy().tobytes()).hexdigest()[:16],
        "epochs": cfg["steps"] * cfg["batch_pairs"] / budget,
        "torch": torch.__version__,
        "platform": platform.platform(),
        "threads": cfg["threads"],
    }
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    curve, best, best_state = [], (-1.0, 0.0), None
    sums, t0 = torch.zeros(2), time.time()
    for step in range(cfg["steps"]):
        for group in opt.param_groups:
            group["lr"] = lr_at(step, cfg)
        idx = schedule[step]
        board, moves, after = (train_t[k][idx].flatten(0, 1) for k in ("board", "moves", "after"))
        legal_loss, board_loss = losses(
            *model(board, moves), board, after, train_t["label"][idx].flatten()
        )
        opt.zero_grad()
        (legal_loss + weight * board_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sums += torch.stack([legal_loss.detach(), board_loss.detach()])
        if (step + 1) % cfg["eval_every"] == 0 or step + 1 == cfg["steps"]:
            logits, after_pred = predict(model, val_t)
            val_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, val_t["label"]
            ).item()
            since = (step + 1) - (curve[-1]["step"] if curve else 0)
            row = {
                "step": step + 1,
                "train_legal_loss": sums[0].item() / since,
                "train_board_loss": sums[1].item() / since,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in metrics(logits, after_pred, val_t).items()},
            }
            sums.zero_()
            curve.append(row)
            log(json.dumps(row))
            # Highest validation pair accuracy; ties go to the lower validation loss.
            if (row["val_pair_acc"], -val_loss) > best:
                best = (row["val_pair_acc"], -val_loss)
                best_state = copy.deepcopy(model.state_dict())
                record["best_step"] = step + 1
    record.update(seconds=round(time.time() - t0, 1), best_val_pair_acc=best[0], curve=curve)
    return record, best_state


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--weight", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    name = run_name(args.budget, args.weight, args.seed)
    record, state = train(
        cfg, args.budget, args.weight, args.seed, log=lambda m: print(m, flush=True)
    )
    for folder in ("runs", "checkpoints"):
        (Path(cfg["results_dir"]) / folder).mkdir(parents=True, exist_ok=True)
    torch.save(state, Path(cfg["results_dir"]) / "checkpoints" / f"{name}.pt")
    path = Path(cfg["results_dir"]) / "runs" / f"{name}.json"
    path.write_text(json.dumps(record, indent=1) + "\n")
    print(f"saved {path} in {record['seconds']}s")


if __name__ == "__main__":
    main()
