"""Fusion variants asked for in the comments on the December 1 deck.

Each variant changes one thing about a design that has already run, so a difference in score
can be attributed to that one thing. All of them are fusion heads for the three-stream codon
grid. Importing this module registers them in ``heads.FUSIONS``, so a launcher or notebook
that trains or reloads one by name imports this module first. ``heads`` does not import it,
which keeps the Newton packages of the earlier recipes unchanged.

Coupled Mamba (comment on slide 12). The first fits used Mamba's default state size, 16, and
two layers; the Coupled Mamba paper's best setting was a state size of 64 and three layers,
and its recurrence reads one direction only.

- ``coupled_mamba_state64``: the state size raised from 16 to 64.
- ``coupled_mamba_layers3``: three layers in place of two.
- ``coupled_mamba_bidirectional``: a second stack reads each row from its last real codon to
  its first, and the two directions are averaged before the final fusion. It has twice the
  Mamba parameters of ``coupled_mamba``, so a gain is not attributable to direction alone.

Coupled Mamba without the TextCNN is not a class here. It is the existing design with the
prediction head replaced, ``coupled_mamba@mean_readout``.

Concatenation (comment on slide 10). ``mamba_bottleneck`` scores like cross-attention and has
no recurrence and no attention. It differs from ``concat`` in two ways: every stream is
projected to one small width, and every stream is normalized before the three are joined.

- ``projected_concat``: the projection without the normalization.
- ``normalized_concat``: the normalization without the projection.

With ``concat`` (neither) and ``mamba_bottleneck`` (both) these two complete the comparison.

Gates (comment on slide 14). ``gelu_gate`` uses neither a softmax nor a sigmoid. Each stream
is projected and then passes through a GELU, which multiplies every feature by the Gaussian
probability of its own value, so each feature gates itself and no stream competes with
another. The fused vector is the sum over streams.
"""
from functools import partial

import torch
from torch import nn

from . import heads
from .coupled_mamba import (CHUNK, D_MODEL, MODALITIES, SHARED_WIDTH, CoupledMambaFusion,
                            MambaBlock)

PAPER_STATE = 64
PAPER_LAYERS = 3


class CoupledMambaState64(CoupledMambaFusion):
    """Coupled Mamba with the paper's state size."""

    def __init__(self, widths, **settings):
        settings.setdefault("d_state", PAPER_STATE)
        super().__init__(widths, **settings)


class CoupledMambaThreeLayers(CoupledMambaFusion):
    """Coupled Mamba with the paper's depth."""

    LAYERS = PAPER_LAYERS


def reverse_real_positions(x, mask):
    """Reverse each row's real positions and leave its padding where it is.

    ``mask`` marks a row's real positions, which come first. Applying this twice returns ``x``.
    """
    lengths = mask.to(torch.long).sum(dim=1, keepdim=True)
    position = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    index = torch.where(position < lengths, lengths - 1 - position, position)
    return x.gather(1, index.unsqueeze(-1).expand_as(x))


class BidirectionalCoupledMamba(CoupledMambaFusion):
    """Coupled Mamba read in both directions, with a separate stack for each."""

    def __init__(self, widths, **settings):
        super().__init__(widths, **settings)
        reference = self.layers[0][self.modalities[0]]
        d_model = self.fuse.in_features // len(self.modalities)
        d_inner, d_conv = reference.conv.weight.shape[0], reference.conv.weight.shape[-1]
        self.backward_layers = nn.ModuleList(
            nn.ModuleDict({m: MambaBlock(d_model, d_inner, reference.d_state, d_conv,
                                         reference.dt_rank)
                           for m in self.modalities})
            for _ in range(self.LAYERS))

    def _stack(self, layers, x, mask, chunk):
        for layer in layers:
            prepared = [layer[m].prepare(x[m], mask) for m in self.modalities]
            ys = self._scan(prepared, [layer[m].transition for m in self.modalities],
                            [layer[m].D for m in self.modalities], chunk)
            x = {m: layer[m].finish(x[m], y, p[1])
                 for m, y, p in zip(self.modalities, ys, prepared)}
        return x

    def modality_streams(self, streams, mask, chunk=CHUNK):
        x = {m: self.project[m](streams[m]) for m in self.modalities}
        forward = self._stack(self.layers, x, mask, chunk)
        backward = self._stack(self.backward_layers,
                               {m: reverse_real_positions(x[m], mask) for m in self.modalities},
                               mask, chunk)
        return {m: 0.5 * (forward[m] + reverse_real_positions(backward[m], mask))
                for m in self.modalities}


class ProjectedConcatFusion(nn.Module):
    """Every stream projected to one width and joined, with no normalization."""

    NORMALIZE = False

    def __init__(self, widths, out_width=SHARED_WIDTH, d_model=D_MODEL):
        super().__init__()
        self.out_width = out_width
        self.project = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(widths[m], d_model), nn.Tanh()) for m in MODALITIES})
        self.fuse = nn.Linear(len(MODALITIES) * d_model, out_width)

    def forward(self, streams, mask):
        joined = torch.cat([self.project[m](streams[m]) for m in MODALITIES], dim=-1)
        return self.fuse(joined) * mask.unsqueeze(-1), {}


class NormalizedConcatFusion(nn.Module):
    """BioLangFusion's concatenation with each stream normalized before the three are joined.

    DNA is projected as ``concat`` projects it; RNA and protein keep their own widths.
    """

    def __init__(self, widths, dna_width=SHARED_WIDTH, out_width=SHARED_WIDTH):
        super().__init__()
        self.out_width = out_width
        self.dna_project = nn.Sequential(nn.Linear(widths["dna"], dna_width), nn.Tanh())
        joined = {"dna": dna_width, "rna": widths["rna"], "prot": widths["prot"]}
        self.norm = nn.ModuleDict({m: nn.LayerNorm(joined[m]) for m in MODALITIES})
        self.fuse = nn.Linear(sum(joined.values()), out_width)

    def forward(self, streams, mask):
        parts = {"dna": self.dna_project(streams["dna"]), "rna": streams["rna"],
                 "prot": streams["prot"]}
        joined = torch.cat([self.norm[m](parts[m]) for m in MODALITIES], dim=-1)
        return self.fuse(joined) * mask.unsqueeze(-1), {}


class GELUGateFusion(nn.Module):
    """Each projected stream gates itself through a GELU; the fused vector is their sum."""

    def __init__(self, widths, out_width=SHARED_WIDTH):
        super().__init__()
        self.out_width = out_width
        self.project = nn.ModuleDict({m: nn.Linear(widths[m], out_width) for m in MODALITIES})

    def forward(self, streams, mask):
        fused = sum(nn.functional.gelu(self.project[m](streams[m])) for m in MODALITIES)
        return fused * mask.unsqueeze(-1), {}


# Keep the December 1 panel and its 128-wide key unchanged. Only the three
# projections and the input dimension of the joining layer grow.
PROJECTION_WIDTHS = {"projected_concat_512": 512, "projected_concat_600": 600}

# Mina asked on 2026-12-09, commenting again on slide 12, for the recurrence at hidden width
# 256 and 512 and at state size 128. Her state 64 and three layers are the two classes above,
# fitted on December 1; those keep their classes and their keys so their fits still match.
# These three are the settings that had no arm. Each moves one argument of the recurrence and
# nothing else, so a difference in score is attributable to that argument.
#
# Her note on state 128: run one seed first, and the other two only if that seed is worth it.
# That is a rule about scheduling rather than about the model, so it lives in the submission
# recipe, not here.
MAMBA_SWEEP = {
    "coupled_mamba_width256": {"d_model": 256},
    "coupled_mamba_width512": {"d_model": 512},
    "coupled_mamba_state128": {"d_state": 128},
}

VARIANTS = {
    "coupled_mamba_state64": CoupledMambaState64,
    "coupled_mamba_layers3": CoupledMambaThreeLayers,
    **{name: partial(CoupledMambaFusion, **settings)
       for name, settings in MAMBA_SWEEP.items()},
    "coupled_mamba_bidirectional": BidirectionalCoupledMamba,
    "projected_concat": ProjectedConcatFusion,
    **{name: partial(ProjectedConcatFusion, d_model=width)
       for name, width in PROJECTION_WIDTHS.items()},
    "normalized_concat": NormalizedConcatFusion,
    "gelu_gate": GELUGateFusion,
}

heads.FUSIONS.update(VARIANTS)
