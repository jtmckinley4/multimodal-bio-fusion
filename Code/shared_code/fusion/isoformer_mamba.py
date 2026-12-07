"""Interleaved Mamba over GTEx's three unaligned streams.

Mina asked on 2026-12-05 for the Mamba recurrence on GTEx as well as on half-life and
translation efficiency. The two asks need different models, and which one is right is decided
by the inputs rather than by preference.

Half-life and translation efficiency put RNA and protein on one grid, position by position,
so the streams can be coupled: each runs its own block and the blocks share a pooled state at
every step, which is [`coupled_mamba`](coupled_mamba.py), and `region_training` uses it there.

The GTEx pilot has no such grid. Its three inputs are a DNA region, a transcript and a
protein, of unrelated lengths, with no position of one corresponding to a position of another.
Coupling them would mean adding the state at step t of a DNA window to the state at step t of
a protein, which asserts a correspondence that does not exist. So here the streams are
interleaved instead: each is projected to one width, marked with a learned embedding saying
which molecule it is, and the three are laid end to end into a single sequence that one
recurrence reads. The state of the first molecule is then carried into the second and the
third, which is the only way a state-space model can relate inputs that do not align. This is
the design `pair_models.InterleavedMambaPairScorer` uses for two unaligned molecules; the
difference here is three streams and a tissue head.

**Order is a choice, and it matters.** A recurrence read in one direction gives the last
molecule the whole state and the first molecule none of it. ``bidirectional`` runs the same
layers over the reversed sequence as well and joins both read-outs, so no molecule is only
ever read first. The declared order is the variant's own, left to right.

**What this replaces, and what it keeps.** It stands in for IsoFormer's cross-attention
aggregation, nothing else: the streams, their crops, their masks, the masked mean pooling and
the linear tissue head are the pilot's. Two differences in cost are worth stating. The scan is
linear in the joined length where cross-attention is quadratic in it, which is why the pilot
needs an attention-cell budget and this does not. And the recurrence puts no constraint on a
stream's width, where the attention needs each width divisible by the head count, so a swapped
encoder cannot be refused here for its width alone.

The scan itself is [`coupled_mamba.scan_chunk`](coupled_mamba.py) with one stream, which is
the same recurrence that module runs for three: with a single stream the pooled state is that
stream's own state, so nothing is averaged and no second implementation exists to drift.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .coupled_mamba import (D_CONV, D_MODEL, D_STATE, EXPAND, MambaBlock, N_LAYERS, CHUNK,
                            scan_chunk)
from .isoformer import MODALITIES, masked_mean, split_aggregation

DESIGN = "interleaved_mamba"


class InterleavedMambaAggregator(nn.Module):
    """Join the selected streams into one sequence, run Mamba over it, predict every tissue."""

    def __init__(self, widths, n_tissues, modalities=MODALITIES, d_model=D_MODEL,
                 expand=EXPAND, d_state=D_STATE, d_conv=D_CONV, layers=N_LAYERS,
                 bidirectional=True, chunk=CHUNK):
        super().__init__()
        modalities = tuple(modalities)
        missing = [m for m in modalities if m not in widths]
        if missing:
            raise ValueError(f"no width given for {missing}")
        if not modalities or len(set(modalities)) != len(modalities):
            raise ValueError("name at least one stream, and each one once")
        self.modalities = modalities
        self.widths = {m: widths[m] for m in modalities}
        self.bidirectional, self.chunk = bidirectional, chunk
        d_inner, dt_rank = expand * d_model, math.ceil(d_model / 16)
        self.project = nn.ModuleDict({
            m: nn.Sequential(nn.Linear(widths[m], d_model), nn.Tanh()) for m in modalities})
        # One embedding per stream, added to each of its tokens: without it the recurrence
        # cannot tell where one molecule ends and the next begins.
        self.molecule = nn.Embedding(len(modalities), d_model)
        directions = 2 if bidirectional else 1
        self.layers = nn.ModuleList(
            nn.ModuleList(MambaBlock(d_model, d_inner, d_state, d_conv, dt_rank)
                          for _ in range(directions))
            for _ in range(layers))
        self.norm = nn.LayerNorm(directions * d_model)
        self.expression = nn.Linear(directions * d_model, n_tissues)

    @property
    def variant(self):
        return "+".join(self.modalities) + "@" + DESIGN

    def join(self, streams, masks):
        """One sequence per row: every stream's real tokens in order, padding once at the end.

        Padding is left at the end rather than kept between the streams, because the causal
        convolution reads the positions before each token: padding in the middle would make a
        row's result depend on the lengths of the other rows in its batch.
        """
        marked, lengths = {}, None
        for index, name in enumerate(self.modalities):
            marked[name] = self.project[name](streams[name]) + self.molecule.weight[index]
            counts = masks[name].sum(1)
            lengths = counts if lengths is None else lengths + counts
        total = int(lengths.max())
        first = marked[self.modalities[0]]
        joined = first.new_zeros(first.shape[0], total, first.shape[-1])
        mask = masks[self.modalities[0]].new_zeros(first.shape[0], total)
        for row in range(joined.shape[0]):
            parts = torch.cat([marked[name][row][masks[name][row]]
                               for name in self.modalities], dim=0)
            joined[row, :parts.shape[0]] = parts
            mask[row, :parts.shape[0]] = True
        return joined, mask

    @staticmethod
    def _reversed_rows(x, mask):
        """Reverse each row's real tokens, leaving its padding at the end.

        Applying this twice returns the original order, which is how a reversed read-out is
        put back beside the forward one.
        """
        lengths = mask.sum(dim=1, keepdim=True)
        positions = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        index = torch.where(positions < lengths, lengths - 1 - positions, positions)
        return torch.gather(x, 1, index.unsqueeze(-1).expand_as(x)), index

    def _scan(self, block, x, mask, reverse):
        """One direction of one layer over the joined sequence, chunk by chunk."""
        index = None
        if reverse:
            x, index = self._reversed_rows(x, mask)
        u, z, delta, b, c = block.prepare(x, mask)
        A, D = block.transition, block.D
        states = [u.new_zeros(u.shape[0], u.shape[2], A.shape[-1])]
        recompute = torch.is_grad_enabled() and self.training
        outputs = []
        for start in range(0, u.shape[1], self.chunk):
            part = slice(start, start + self.chunk)
            # One stream, so the pooled state of coupled_mamba's rule is that stream's own.
            args = (True, states, [delta[:, part]], [u[:, part]], [b[:, part]], [c[:, part]],
                    [A], [D])
            ys, states = (checkpoint(scan_chunk, *args, use_reentrant=False,
                                     preserve_rng_state=False) if recompute
                          else scan_chunk(*args))
            outputs.append(ys[0])
        out = block.finish(x, torch.cat(outputs, dim=1), z) * mask.unsqueeze(-1)
        if index is None:
            return out
        return torch.gather(out, 1, index.unsqueeze(-1).expand_as(out))

    def forward(self, batch):
        streams = {m: batch.streams[m] for m in self.modalities}
        masks = {m: batch.masks[m] for m in self.modalities}
        joined, mask = self.join(streams, masks)
        reads = [joined] * (2 if self.bidirectional else 1)
        for layer in self.layers:
            reads = [self._scan(block, read, mask, reverse=bool(direction))
                     for direction, (block, read) in enumerate(zip(layer, reads))]
        pooled = torch.cat([masked_mean(read, mask) for read in reads], dim=-1)
        return self.expression(self.norm(pooled)), {}


def split_variant(variant):
    """``'dna+rna+prot@interleaved_mamba'`` into its streams and its design, or no design.

    One parser for GTEx variant names lives in ``isoformer``, because both aggregations are
    named the same way and a second reading of the same string is how the two drift apart.
    """
    base, design = split_aggregation(variant)
    if design is not None and design != DESIGN:
        raise ValueError(f"{design!r} is not this module's design; expected {DESIGN!r}")
    return base, design


def declared_parameters(widths, n_tissues, modalities=MODALITIES, d_model=D_MODEL,
                        expand=EXPAND, d_state=D_STATE, d_conv=D_CONV, layers=N_LAYERS,
                        bidirectional=True):
    """Count the aggregator's parameters without building it, term by term."""
    modalities = tuple(modalities)
    missing = [m for m in modalities if m not in widths]
    if missing:
        raise ValueError(f"no width given for {missing}")
    d_inner, dt_rank = expand * d_model, math.ceil(d_model / 16)
    block = (2 * d_model
             + d_model * 2 * d_inner + 2 * d_inner
             + d_inner * d_conv + d_inner
             + d_inner * (dt_rank + 2 * d_state)
             + dt_rank * d_inner + d_inner
             + d_inner * d_state
             + d_inner
             + d_inner * d_model + d_model)
    directions = 2 if bidirectional else 1
    project = sum(widths[m] * d_model + d_model for m in modalities)
    molecule = len(modalities) * d_model
    blocks = layers * directions
    head = 2 * directions * d_model + (directions * d_model + 1) * n_tissues
    return {"total": project + molecule + blocks * block + head,
            "per_block": block, "blocks": blocks}


def build(widths, n_tissues, variant, **kwargs):
    """A GTEx model by name: the pilot's aggregation, or interleaved Mamba over the same streams."""
    from . import isoformer

    split_variant(variant)      # refuse another module's design here rather than downstream
    return isoformer.build(widths, n_tissues, variant, **kwargs)


def builder(streams, variant, config, **kwargs):
    """The signature ``train.run`` passes a builder, for either aggregation."""
    return build(streams.widths, streams.n_tissues, variant, **kwargs)
