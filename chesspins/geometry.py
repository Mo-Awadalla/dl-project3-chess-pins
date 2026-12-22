"""Board symmetries and the canonical pin geometry used to group splits."""

from functools import lru_cache

DIRS = {
    "rook": ((1, 0), (-1, 0), (0, 1), (0, -1)),
    "bishop": ((1, 1), (1, -1), (-1, 1), (-1, -1)),
}


def sq(file: int, rank: int) -> int:
    return rank * 8 + file


def on_board(file: int, rank: int) -> bool:
    return 0 <= file < 8 and 0 <= rank < 8


def transform(square: int, t: int) -> int:
    """Apply one of the 8 board symmetries (t in 0..7) to a square."""
    f, r = square % 8, square // 8
    if t & 1:
        f = 7 - f
    if t & 2:
        r = 7 - r
    if t & 4:
        f, r = r, f
    return sq(f, r)


def ray(origin: int, direction: tuple[int, int]) -> list[int]:
    """Squares strictly beyond origin in a direction, nearest first."""
    f, r = origin % 8 + direction[0], origin // 8 + direction[1]
    out = []
    while on_board(f, r):
        out.append(sq(f, r))
        f, r = f + direction[0], r + direction[1]
    return out


def between(a: int, b: int) -> list[int]:
    """Squares strictly between two aligned squares (empty if not aligned)."""
    for dirs in DIRS.values():
        for d in dirs:
            squares = ray(a, d)
            if b in squares:
                return squares[: squares.index(b)]
    return []


def canonical_group(king: int, knight: int) -> tuple[int, int]:
    """King/knight geometry up to rotation and reflection.

    The pinning slider's distance is deliberately left out: two pins that differ only in how far
    away the slider stands are near-duplicates, so they must share a split.
    """
    return min((transform(king, t), transform(knight, t)) for t in range(8))


@lru_cache
def pin_groups(family: str) -> list[tuple[int, int]]:
    """Every canonical (king, knight) geometry with a reachable slider square behind the knight.

    If a corner is the only square behind the knight, no bishop can move there in one step: the
    corner's single diagonal is blocked by the knight. Those geometries are left out.
    """
    groups = set()
    for king in range(64):
        for d in DIRS[family]:
            for knight in ray(king, d)[:-1]:
                if family == "bishop" and set(ray(knight, d)) <= {0, 7, 56, 63}:
                    continue
                groups.add(canonical_group(king, knight))
    return sorted(groups)
