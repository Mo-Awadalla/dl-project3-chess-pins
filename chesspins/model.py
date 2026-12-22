"""A small transformer encoder that scores one candidate knight move.

Input: the board before the opponent moves, the opponent's move, and the candidate move.
The model never receives the board after the opponent's move.
"""

import torch
import torch.nn.functional as F
from torch import nn

N_PIECES = 13  # empty, 6 own, 6 opponent


class Block(nn.Module):
    def __init__(self, d: int, heads: int):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        att = F.scaled_dot_product_attention(q, k, v)
        x = x + self.proj(att.transpose(1, 2).reshape(b, n, d))
        return x + self.mlp(self.norm2(x))


class PinTransformer(nn.Module):
    """69 tokens: 1 readout, 64 board squares, and 4 move squares.

    A square's embedding is a file embedding plus a rank embedding, shared by board and move tokens.
    Both heads always exist. The baseline sets the board loss weight to zero.
    """

    def __init__(self, d: int, layers: int, heads: int):
        super().__init__()
        self.piece = nn.Embedding(N_PIECES, d)
        self.file, self.rank = nn.Embedding(8, d), nn.Embedding(8, d)
        self.role = nn.Embedding(4, d)  # opponent from/to, candidate from/to
        self.readout = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.legal_head = nn.Linear(d, 1)
        self.board_head = nn.Linear(d, N_PIECES)
        self.register_buffer("squares", torch.arange(64), persistent=False)
        for emb in (self.piece, self.file, self.rank, self.role):
            nn.init.normal_(emb.weight, std=0.5)

    def square(self, s):
        return self.file(s % 8) + self.rank(s // 8)

    def forward(self, board, moves):
        """board (B, 64), moves (B, 4) -> legality logits (B,), board logits (B, 64, 13)."""
        squares = self.piece(board) + self.square(self.squares)
        actions = self.square(moves) + self.role.weight
        x = torch.cat([self.readout.expand(len(board), -1, -1), squares, actions], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.legal_head(x[:, 0]).squeeze(-1), self.board_head(x[:, 1:65])


def losses(legal_logits, board_logits, board, after, label):
    """Legality cross-entropy, and board cross-entropy.

    One move changes 2 of 64 squares, so a plain mean would mostly reward copying the input. The
    board loss averages the changed squares and the unchanged squares separately, then averages
    those two numbers.
    """
    legal = F.binary_cross_entropy_with_logits(legal_logits, label)
    ce = F.cross_entropy(board_logits.flatten(0, 1), after.flatten(), reduction="none")
    changed = (board != after).flatten()
    return legal, 0.5 * (ce[changed].mean() + ce[~changed].mean())
