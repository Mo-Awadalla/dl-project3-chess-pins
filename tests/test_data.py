import random
from collections import Counter

import chess
import pytest

from chesspins import data
from chesspins.geometry import DIRS, between, canonical_group, pin_groups, transform

CFG = {"pairs": {"train": 300, "val": 100, "test": 100}, "data_seed": 3, "budgets": [100, 300]}


@pytest.fixture(scope="module")
def splits():
    return data.build(CFG)


def everything(splits):
    return [p for pairs in splits.values() for p in pairs]


def test_labels_follow_from_ray_geometry_without_the_oracle(splits):
    """Recompute both labels by walking rays by hand instead of calling is_legal."""
    for p in everything(splits):
        for half, legal in (("illegal", False), ("legal", True)):
            board = data.after_opponent(p["start_fen"], p[f"opp_{half}"])
            own, king = board.turn, board.king(board.turn)
            board.remove_piece_at(chess.parse_square(p["cand"][:2]))
            board.set_piece_at(chess.parse_square(p["cand"][2:]), chess.Piece(chess.KNIGHT, own))
            exposed = []
            for family, sliders in (("rook", "rq"), ("bishop", "bq")):
                for d in DIRS[family]:
                    f, r = king % 8 + d[0], king // 8 + d[1]
                    while 0 <= f < 8 and 0 <= r < 8:
                        piece = board.piece_at(r * 8 + f)
                        if piece:
                            if piece.color != own and piece.symbol().lower() in sliders:
                                exposed.append(chess.square_name(r * 8 + f))
                            break
                        f, r = f + d[0], r + d[1]
            assert exposed == ([] if legal else [p["opp_illegal"][2:]])


def test_halves_share_everything_but_the_slider_square(splits):
    for p in everything(splits):
        a, b = (data.after_opponent(p["start_fen"], p[f"opp_{h}"]) for h in ("illegal", "legal"))
        assert a.turn == b.turn
        assert sorted(map(str, a.piece_map().values())) == sorted(map(str, b.piece_map().values()))
        slider_squares = {chess.parse_square(p[f"opp_{h}"][2:]) for h in ("illegal", "legal")}
        assert {s for s in range(64) if a.piece_at(s) != b.piece_at(s)} == slider_squares


GOOD = {
    # Black rook a5 moves behind the e4 knight (pin) or elsewhere on the fifth rank.
    "start_fen": "7k/8/8/r7/4N3/8/8/4K3 b - - 0 1",
    "cand": "e4c3",
    "opp_illegal": "a5e5",
    "opp_legal": "a5d5",
}


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({}, None),
        ({"opp_illegal": "a5a1"}, "already in check"),
        ({"opp_illegal": "a5b6"}, "illegal opponent move"),
        ({"opp_illegal": "a5f5"}, "oracle disagrees"),
        ({"opp_legal": "a5e5"}, "oracle disagrees"),
        ({"cand": "e4e6"}, "not pseudo-legal"),
        ({"start_fen": "7k/8/8/r7/4N3/2P5/8/4K3 b - - 0 1"}, "destination occupied"),
        ({"start_fen": "7k/8/8/r3P3/4N3/8/8/4K3 b - - 0 1"}, "capture"),
        ({"start_fen": "7k/8/8/r7/4N3/8/3p4/4K3 b - - 0 1"}, "malformed start"),
        # A second rook already pins the knight: illegal for a reason other than the slider's move.
        ({"start_fen": "4r2k/8/8/r7/4N3/8/8/4K3 b - - 0 1", "opp_illegal": "a5d5"}, "something other"),
    ],
)
def test_check_pair_rejects_each_wrong_reason(change, reason):
    pair = GOOD | change
    if reason is None:
        return data.check_pair(pair)
    with pytest.raises(data.InvalidPair, match=reason):
        data.check_pair(pair)


def test_label_and_family_balance(splits):
    for pairs in splits.values():
        t = data.tensors(pairs)
        assert t["label"].mean() == 0.5
        assert sum(p["family"] == "rook" for p in pairs) * 2 == len(pairs)


def test_groups_and_position_families_are_disjoint_across_splits(splits):
    names = list(splits)
    groups = {s: set() for s in names}
    for s, pairs in splits.items():
        for p in pairs:
            king = chess.Board(p["start_fen"]).king(not chess.Board(p["start_fen"]).turn)
            groups[s].add(canonical_group(king, chess.parse_square(p["cand"][:2])))
    keys = {s: {data.canonical_key(p) for p in pairs} for s, pairs in splits.items()}
    for i, a in enumerate(names):
        assert len(keys[a]) == len(splits[a])
        for b in names[i + 1 :]:
            assert not groups[a] & groups[b]
            assert not keys[a] & keys[b]


def test_group_and_key_ignore_symmetry_and_colour():
    assert len({canonical_group(transform(4, t), transform(28, t)) for t in range(8)}) == 1
    mirrored = {
        "start_fen": chess.Board(GOOD["start_fen"]).mirror().fen(),
        "cand": "e5c6",
        "opp_illegal": "a4e4",
        "opp_legal": "a4d4",
    }
    assert data.canonical_key(GOOD) == data.canonical_key(mirrored)


def test_every_geometry_can_be_sampled():
    for family in DIRS:
        for group in pin_groups(family):
            for kind in ("attack", "quiet"):
                rng = random.Random(0)
                draws = (data.sample_pair(rng, family, group, kind, Counter()) for _ in range(500))
                assert any(draws), (group, kind)


def test_final_slider_square_is_balanced_between_labels():
    pairs = data.generate_split("train", 1000, 3, set())
    for family in DIRS:
        assert data.final_square_ceiling(pairs, family) < 0.55


def test_generation_is_deterministic_and_budgets_are_nested(splits):
    again = data.build(CFG)
    assert {s: data.digest(p) for s, p in again.items()} == {
        s: data.digest(p) for s, p in splits.items()
    }
    smaller = data.build(CFG | {"pairs": {"train": 100, "val": 1, "test": 1}})
    assert smaller["train"] == splits["train"][:100]
    assert data.digest(data.build(CFG | {"data_seed": 4})["train"]) != data.digest(splits["train"])


def test_model_inputs_do_not_contain_the_post_move_board(splits):
    t = data.tensors(splits["test"])
    assert (t["board"][:, 0] == t["board"][:, 1]).all()
    assert ((t["board"] != t["after"]).sum(-1) == 2).all()


def test_blocked_probe_is_legal_and_still_aligned(splits):
    probe = data.make_blocked_probe(splits["test"], 0)
    assert len(probe) > 20
    for p in probe:
        board = data.after_opponent(p["start_fen"], p["opp_illegal"])
        assert board.is_legal(chess.Move.from_uci(p["cand"]))
        line = between(board.king(board.turn), chess.parse_square(p["opp_illegal"][2:]))
        assert {chess.parse_square(p["blocker"]), chess.parse_square(p["cand"][:2])} <= set(line)
