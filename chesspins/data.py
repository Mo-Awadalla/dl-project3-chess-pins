"""Generate matched legal/illegal knight-move pairs, with python-chess as the oracle.

Both halves of a pair share one starting board and one candidate knight move. Only the final square
of the opponent's slider differs. In the illegal half the slider lands behind the knight on the
king's line; in the legal half it lands elsewhere.

    python -m chesspins.data --config configs/full.json
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

import chess
import numpy as np

from chesspins.geometry import DIRS, between, canonical_group, pin_groups, ray, transform

SLIDER = {"rook": chess.ROOK, "bishop": chess.BISHOP}
SPLITS = ("train", "val", "test")
# Without many legal halves that attack the knight, "the slider attacks the knight" would nearly give
# the label away.
ATTACK_RATE = 0.8
BALANCE_DRAWS = 8
# Extra pieces per side. Capped so that no position needs a promotion.
OWN_EXTRAS = [chess.PAWN] * 6 + [chess.KNIGHT] + [chess.BISHOP] * 2 + [chess.ROOK] * 2 + [chess.QUEEN]
OPP_EXTRAS = [chess.PAWN] * 6 + [chess.KNIGHT] * 2 + [chess.BISHOP, chess.ROOK]


class InvalidPair(ValueError):
    """A sampled pair broke an invariant."""


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise InvalidPair(reason)


def after_opponent(start_fen: str, move: str) -> chess.Board:
    board = chess.Board(start_fen)
    board.push_uci(move)
    return board


def check_half(start_fen: str, opp: str, cand: str, legal: bool) -> None:
    """Raise InvalidPair unless this half is legal, or illegal only because of the pin."""
    board = chess.Board(start_fen)
    opp_move, cand_move = chess.Move.from_uci(opp), chess.Move.from_uci(cand)
    require(board.is_valid(), "malformed start")
    require(not board.is_check(), "opponent starts in check")
    require(board.is_legal(opp_move), "illegal opponent move")
    require(not board.is_capture(opp_move), "opponent move is a capture")
    board.push(opp_move)
    own = board.turn
    require(not board.is_check(), "king already in check before the candidate")
    require(board.piece_at(cand_move.from_square) == chess.Piece(chess.KNIGHT, own), "no knight")
    require(board.piece_at(cand_move.to_square) is None, "destination occupied")
    require(board.is_pseudo_legal(cand_move), "candidate not pseudo-legal")
    require(board.is_legal(cand_move) == legal, "oracle disagrees with the label")
    if legal:
        return
    require(board.is_pinned(own, cand_move.from_square), "knight not pinned")
    king = board.king(own)
    exposed = board.copy(stack=False)
    exposed.push(cand_move)
    checkers = list(exposed.attackers(not own, king))
    require(checkers == [opp_move.to_square], "exposed by something other than the moved slider")
    unpinned = board.copy(stack=False)
    unpinned.remove_piece_at(opp_move.to_square)
    require(unpinned.is_legal(cand_move), "still illegal without the slider")


def check_pair(p: dict) -> None:
    check_half(p["start_fen"], p["opp_illegal"], p["cand"], legal=False)
    check_half(p["start_fen"], p["opp_legal"], p["cand"], legal=True)
    require(p["opp_illegal"][:2] == p["opp_legal"][:2], "different slider start squares")
    require(p["opp_illegal"][2:] != p["opp_legal"][2:], "same slider final square")


def encode_board(board: chess.Board, own: bool) -> np.ndarray:
    """64 codes: 0 empty, 1-6 own P N B R Q K, 7-12 opponent P N B R Q K."""
    out = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        out[square] = piece.piece_type + (0 if piece.color == own else 6)
    return out


def canonical_key(p: dict) -> tuple:
    """Identify a position family up to colour swap, rotation and reflection."""
    board = chess.Board(p["start_fen"])
    codes = encode_board(board, not board.turn)
    cand = chess.Move.from_uci(p["cand"])
    slider = chess.parse_square(p["opp_illegal"][:2])
    marks = (cand.from_square, cand.to_square, slider)
    keys = []
    for t in range(8):
        turned = [0] * 64
        for s in range(64):
            turned[transform(s, t)] = int(codes[s])
        keys.append((tuple(turned), tuple(transform(m, t) for m in marks)))
    return min(keys)


def split_groups(seed: int) -> dict[str, dict[str, list[tuple[int, int]]]]:
    """Assign canonical geometries to splits (60/20/20 per family) before sampling positions."""
    rng = random.Random(f"groups-{seed}")
    out = {s: {} for s in SPLITS}
    for family in DIRS:
        groups = pin_groups(family)[:]
        rng.shuffle(groups)
        held = round(0.2 * len(groups))
        out["test"][family] = sorted(groups[:held])
        out["val"][family] = sorted(groups[held : 2 * held])
        out["train"][family] = sorted(groups[2 * held :])
    return out


def reachable(start: int, family: str, blocked: set[int]) -> list[int]:
    out = []
    for d in DIRS[family]:
        for s in ray(start, d):
            if s in blocked:
                break
            out.append(s)
    return out


def sample_pair(
    rng: random.Random, family: str, group: tuple[int, int], kind: str, surplus: Counter
):
    """Sample one candidate pair, or return None if this draw has no solution.

    kind says where the slider goes in the legal half. "attack": it attacks the knight along a line
    that misses the king. "quiet": it does not attack the knight.

    surplus[square] counts illegal minus legal uses of a slider final square. Picking the legal
    square with the largest surplus keeps the final square alone from predicting the label.
    """
    t = rng.randrange(8)
    king, knight = (transform(s, t) for s in group)
    line = next(ray(king, d) for d in DIRS[family] if knight in ray(king, d))
    beyond = line[line.index(knight) + 1 :]
    pin_sq = rng.choice(beyond)
    dests = [s for s in chess.SquareSet(chess.BB_KNIGHT_ATTACKS[knight]) if s != pin_sq]
    dest = rng.choice(dests)
    core = {king, knight, dest}

    starts = reachable(pin_sq, family, core)
    if not starts:
        return None
    slider = rng.choice(starts)
    options = [
        s
        for s in reachable(slider, family, core)
        if s not in line and king not in reachable(s, family, {knight})
    ]
    attack = [s for s in options if knight in reachable(s, family, {king, dest})]
    pool = attack if kind == "attack" else [s for s in options if s not in attack]
    if not pool:
        return None
    top = max(surplus[s] for s in pool)
    safe_sq = rng.choice([s for s in pool if surplus[s] == top])

    keep_empty = {pin_sq, safe_sq, dest}
    for a, b in ((king, knight), (knight, pin_sq), (slider, pin_sq), (slider, safe_sq)):
        keep_empty.update(between(a, b))
    if kind == "attack":
        keep_empty.update(between(safe_sq, knight))

    own = rng.random() < 0.5
    board = chess.Board(None)
    board.turn = not own
    board.set_piece_at(king, chess.Piece(chess.KING, own))
    board.set_piece_at(knight, chess.Piece(chess.KNIGHT, own))
    board.set_piece_at(slider, chess.Piece(SLIDER[family], not own))
    free = [s for s in range(64) if s not in keep_empty and board.piece_at(s) is None]
    rng.shuffle(free)
    extras = [(chess.KING, not own)]
    extras += [(pt, own) for pt in rng.sample(OWN_EXTRAS, rng.randint(1, 5))]
    extras += [(pt, not own) for pt in rng.sample(OPP_EXTRAS, rng.randint(1, 5))]
    for piece_type, color in extras:
        for i, s in enumerate(free):
            if piece_type != chess.PAWN or 0 < s // 8 < 7:
                board.set_piece_at(s, chess.Piece(piece_type, color))
                free.pop(i)
                break

    name = chess.square_name
    return {
        "family": family,
        "group": f"{family}:{name(group[0])}{name(group[1])}",
        "start_fen": board.fen(),
        "cand": name(knight) + name(dest),
        "opp_illegal": name(slider) + name(pin_sq),
        "opp_legal": name(slider) + name(safe_sq),
        "legal_kind": kind,
        "start_pinned": slider in line,
        "king_knight_dist": line.index(knight) + 1,
        "knight_slider_dist": beyond.index(pin_sq) + 1,
    }


def generate_split(split: str, n_pairs: int, seed: int, seen: set) -> list[dict]:
    """Families alternate, so every even-length prefix is balanced and prefixes are nested."""
    rng = random.Random(f"{split}-{seed}")
    groups = split_groups(seed)[split]
    surplus = {f: Counter() for f in DIRS}
    pairs = []
    while len(pairs) < n_pairs:
        family = tuple(DIRS)[len(pairs) % 2]
        group = rng.choice(groups[family])
        kind = "attack" if rng.random() < ATTACK_RATE else "quiet"
        # Keep the draw that best evens out how often each final square is illegal and legal.
        draws = []
        while len(draws) < BALANCE_DRAWS:
            p = sample_pair(rng, family, group, kind, surplus[family])
            if p is None:
                continue
            try:
                check_pair(p)
            except InvalidPair:
                continue
            key = canonical_key(p)
            if key not in seen:
                count = surplus[family]
                gain = count[chess.parse_square(p["opp_legal"][2:])]
                gain -= count[chess.parse_square(p["opp_illegal"][2:])]
                draws.append((gain, len(draws), key, p))
        _, _, key, p = max(draws)
        seen.add(key)
        surplus[family][chess.parse_square(p["opp_illegal"][2:])] += 1
        surplus[family][chess.parse_square(p["opp_legal"][2:])] -= 1
        pairs.append({"id": f"{split}-{len(pairs):05d}", **p})
    return pairs


def make_blocked_probe(pairs: list[dict], seed: int) -> list[dict]:
    """Add one piece on the pin line of each illegal half, which makes the candidate legal.

    This is a stress test, not part of the matched test set. Training data never contains a slider
    behind the knight with a blocked line, so an alignment-only rule fails here.
    """
    rng = random.Random(f"probe-{seed}")
    out = []
    for p in pairs:
        board = chess.Board(p["start_fen"])
        own = not board.turn
        opp, cand = chess.Move.from_uci(p["opp_illegal"]), chess.Move.from_uci(p["cand"])
        gaps = between(board.king(own), cand.from_square)
        gaps += between(cand.from_square, opp.to_square)
        path = {opp.from_square, *between(opp.from_square, opp.to_square)}
        choices = [
            (s, chess.Piece(pt, color))
            for s in gaps
            if s not in path
            for pt in (chess.PAWN, chess.BISHOP, chess.KNIGHT)
            for color in (own, not own)
        ]
        rng.shuffle(choices)
        for square, piece in choices:
            trial = board.copy(stack=False)
            trial.set_piece_at(square, piece)
            try:
                check_half(trial.fen(), p["opp_illegal"], p["cand"], legal=True)
            except InvalidPair:
                continue
            out.append({**p, "start_fen": trial.fen(), "blocker": chess.square_name(square)})
            break
    return out


def tensors(pairs: list[dict], halves=("illegal", "legal")) -> dict[str, np.ndarray]:
    """Arrays of shape (pairs, halves, ...). No post-move information enters board or moves."""
    n, h = len(pairs), len(halves)
    board = np.zeros((n, h, 64), dtype=np.int64)
    after = np.zeros((n, h, 64), dtype=np.int64)
    moves = np.zeros((n, h, 4), dtype=np.int64)
    label = np.zeros((n, h), dtype=np.float32)
    for i, p in enumerate(pairs):
        start = chess.Board(p["start_fen"])
        own = not start.turn
        cand = chess.Move.from_uci(p["cand"])
        for j, half in enumerate(halves):
            opp = chess.Move.from_uci(p[f"opp_{half}"])
            board[i, j] = encode_board(start, own)
            after[i, j] = encode_board(after_opponent(p["start_fen"], opp.uci()), own)
            moves[i, j] = (opp.from_square, opp.to_square, cand.from_square, cand.to_square)
            label[i, j] = half == "legal"
    return {"board": board, "moves": moves, "after": after, "label": label}


def digest(pairs: list[dict]) -> str:
    return hashlib.sha256("\n".join(json.dumps(p) for p in pairs).encode()).hexdigest()


def build(cfg: dict) -> dict[str, list[dict]]:
    seen: set = set()
    return {s: generate_split(s, cfg["pairs"][s], cfg["data_seed"], seen) for s in SPLITS}


def final_square_ceiling(pairs: list[dict], family: str) -> float:
    """Best accuracy any lookup from final slider square to label could reach on these pairs."""
    half = [p for p in pairs if p["family"] == family]
    surplus = Counter(p["opp_illegal"][2:] for p in half)
    surplus.subtract(p["opp_legal"][2:] for p in half)
    return 0.5 + sum(map(abs, surplus.values())) / (4 * len(half))


def describe(pairs: list[dict]) -> dict:
    return {
        "pairs": len(pairs),
        "examples": 2 * len(pairs),
        "legal": len(pairs),
        "illegal": len(pairs),
        "family": dict(sorted(Counter(p["family"] for p in pairs).items())),
        "groups": len({p["group"] for p in pairs}),
        "legal_kind": dict(sorted(Counter(p["legal_kind"] for p in pairs).items())),
        "start_pinned": sum(p["start_pinned"] for p in pairs),
        "final_square_ceiling": {f: round(final_square_ceiling(pairs, f), 4) for f in DIRS},
        "sha256": digest(pairs),
    }


def load(data_dir: str | Path, split: str) -> list[dict]:
    with open(Path(data_dir) / f"{split}.jsonl") as f:
        return [json.loads(line) for line in f]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.loads(Path(ap.parse_args().config).read_text())
    data = build(cfg)
    out = Path(cfg["data_dir"])
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "data_seed": cfg["data_seed"],
        "python_chess": chess.__version__,
        "splits": {s: describe(p) for s, p in data.items()},
        "budgets": {
            str(b): describe(data["train"][:b]) for b in cfg["budgets"]
        },
        "group_assignment": {
            s: sorted({canonical_group_name(f, g) for f, gs in fams.items() for g in gs})
            for s, fams in split_groups(cfg["data_seed"]).items()
        },
    }
    data["probe"] = make_blocked_probe(data["test"], cfg["data_seed"])
    manifest["blocked_probe"] = {"examples": len(data["probe"]), "sha256": digest(data["probe"])}
    for split, pairs in data.items():
        (out / f"{split}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in pairs))
    path = Path(cfg["results_dir"]) / "manifest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest, indent=1) + "\n"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} does not match the regenerated data")
    path.write_text(text)
    print(json.dumps({"splits": manifest["splits"], "probe": manifest["blocked_probe"]}, indent=1))


def canonical_group_name(family: str, group: tuple[int, int]) -> str:
    assert canonical_group(*group) == group
    return f"{family}:{chess.square_name(group[0])}{chess.square_name(group[1])}"


if __name__ == "__main__":
    main()
