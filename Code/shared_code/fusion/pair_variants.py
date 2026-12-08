"""Interleaved Mamba variants for the pair tasks, from the comment on slide 13 of December 1.

Mina asked whether interleaved Mamba can be improved where the RNA is held out, the split on
which cross-attention leads it. The December 9 deck gives one reading to test: cross-attention
links any RNA base to any protein residue in one step, while interleaved Mamba must carry the
first molecule through a state of size 16 before it reads the second. Each variant here changes
one thing about ``interleaved_mamba`` that bears on that reading:

- ``interleaved_mamba__right_left``: the second molecule is placed first. The design already
  reads the joined sequence in both directions, so this changes which molecule each pass meets
  first and nothing else.
- ``interleaved_mamba__state64``: the state size raised from 16 to 64, the Coupled Mamba
  paper's best setting, so more of the first molecule can survive to the second.
- ``interleaved_mamba__layers3``: three layers in place of two.
- ``interleaved_mamba__attended``: before the Mamba pass, each molecule's tokens attend to the
  other's and the update is added to them, which gives the direct token-to-token link the
  plain design lacks. It adds two attention blocks, so a gain is not attributable to the link
  alone without the cross-attention arm beside it.

Importing this module registers the new scorer in ``pair_models.PAIR_SCORERS`` and the four keys
in ``pair_study.OPTIONAL``. Neither of those modules imports this one, so the partner-table
packages already on Newton are unchanged.
"""

import torch
from torch import nn

from . import pair_models, pair_study
from .pair_models import DROPOUT, N_HEADS, SIDES, InterleavedMambaPairScorer

PAPER_STATE = 64
PAPER_LAYERS = 3


class AttendedInterleavedMamba(InterleavedMambaPairScorer):
    """Interleaved Mamba whose tokens first attend to the other molecule."""

    def __init__(self, widths, n_heads=N_HEADS, **settings):
        super().__init__(widths, **settings)
        d_model = self.molecule.embedding_dim
        dropout = settings.get("dropout", DROPOUT)
        self.attend = nn.ModuleDict({
            side: nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
            for side in SIDES})
        self.attend_norm = nn.ModuleDict({side: nn.LayerNorm(d_model) for side in SIDES})

    def join(self, left, right, left_mask, right_mask):
        """The base design's joined sequence, built from tokens that have seen the other side."""
        tokens = {"left": self.project["left"](left) + self.molecule.weight[0],
                  "right": self.project["right"](right) + self.molecule.weight[1]}
        masks = {"left": left_mask, "right": right_mask}
        other = {"left": "right", "right": "left"}
        streams = {}
        for side in SIDES:
            update, _ = self.attend[side](tokens[side], tokens[other[side]], tokens[other[side]],
                                          key_padding_mask=~masks[other[side]],
                                          need_weights=False)
            streams[side] = (self.attend_norm[side](tokens[side] + update)
                             * masks[side].unsqueeze(-1))
        first, second = self.order
        lengths = masks[first].sum(1) + masks[second].sum(1)
        total = int(lengths.max())
        joined = streams[first].new_zeros(streams[first].shape[0], total,
                                          streams[first].shape[-1])
        mask = masks[first].new_zeros(streams[first].shape[0], total)
        for row in range(joined.shape[0]):
            parts = torch.cat([streams[first][row][masks[first][row]],
                               streams[second][row][masks[second][row]]], dim=0)
            joined[row, :parts.shape[0]] = parts
            mask[row, :parts.shape[0]] = True
        return joined, mask


VARIANTS = {
    "interleaved_mamba__right_left": ("interleaved_mamba", {"order": "right_left"}),
    "interleaved_mamba__state64": ("interleaved_mamba", {"d_state": PAPER_STATE}),
    "interleaved_mamba__layers3": ("interleaved_mamba", {"layers": PAPER_LAYERS}),
    "interleaved_mamba__attended": ("attended_interleaved_mamba", {}),
}
KEYS = tuple(VARIANTS)

pair_models.PAIR_SCORERS["attended_interleaved_mamba"] = AttendedInterleavedMamba
pair_study.OPTIONAL.update(VARIANTS)
