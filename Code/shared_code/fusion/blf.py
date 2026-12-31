"""BioLangFusion assembled: the cached token streams, the codon grid, a head, a prediction.

The model is the paper's: resample the three streams onto the codon grid, fuse them one of
three ways, and read the fused stream with a fixed TextCNN head. Unimodal baselines are the
same head on one stream at its own resolution, which is what "single-modal baseline" has to
mean when no alignment is needed.

Reading the streams is the part the paper does not describe. The caches written in
Code/stage3/blf_token_embeddings.ipynb hold one row per benchmark sequence, in the file's
own order, so a row index selects the same sequence in all three caches and in the
benchmark frame. Rows are padded to the longest in their batch, each stream on its own
time axis, and the number of codons in each row travels with the batch: it is what the
grid resamples to and what the mask is built from.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from .. import datasets as datasets_module
from ..encoders import ENCODERS
from .codon_grid import CODON_LENGTH, CodonGrid, mask_of
from .heads import FUSIONS, SHARED_WIDTH
from .run_identity import split_prediction_head
from .textcnn import DEFAULT_CHANNELS, TextCNN
from .token_embeddings import grid_resolution, summarize, tokens_for_length

# BioLangFusion's own three encoders, in the order the fusion heads expect them.
ENCODER_OF_MODALITY = {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}
MODALITIES = tuple(ENCODER_OF_MODALITY)


@dataclass
class BenchmarkStreams:
    """One benchmark's rows and its three token caches, opened together."""

    key: str
    rows: object
    caches: dict
    task: str
    label_column: str = "Value"
    split_column: str = "Split"
    # Which encoder fills each modality; BioLangFusion's own unless Phase B swaps one.
    encoders: dict = field(default_factory=lambda: dict(ENCODER_OF_MODALITY))

    @classmethod
    def open(cls, key, cache_root, encoder_of_modality=None):
        encoder_of_modality = {**ENCODER_OF_MODALITY, **(encoder_of_modality or {})}
        spec = datasets_module.DATASETS[key]
        rows = datasets_module.blf_benchmark_rows(key)
        caches = {}
        streams = cls(key, rows, caches, spec.task, spec.label_column, spec.split_column,
                      encoders=encoder_of_modality)
        try:
            for modality, encoder in encoder_of_modality.items():
                caches[modality] = summarize(f"{cache_root}/{key}/{encoder}")
            streams.check()
            return streams
        except BaseException as error:
            # This call owns partially opened caches until it returns successfully.
            try:
                streams.close()
            except BaseException as cleanup_error:
                if hasattr(error, "add_note"):
                    error.add_note(f"BLF cache cleanup also failed: {cleanup_error}")
                    for note in getattr(cleanup_error, "__notes__", ()):
                        error.add_note(note)
            raise

    def check(self):
        """Every cache must hold one row per sequence, with the token count its length implies.

        The count comes from the encoder's tokenization: one per nucleotide, per codon, or
        per 6-mer with the single-nucleotide remainder (token_embeddings.tokens_for_length).
        """
        nucleotides = self.rows["length"].to_numpy()
        for modality, cache in self.caches.items():
            if len(cache) != len(self.rows):
                raise ValueError(
                    f"{self.key}/{modality}: {len(cache)} cached rows for {len(self.rows)} "
                    "sequences; the cache was built from a different row set.")
            encoder = ENCODERS[self.encoders[modality]]
            grid_resolution(encoder.key)          # raises for an encoder the grid cannot place
            expected = [tokens_for_length(encoder, int(n)) for n in nucleotides]
            if not np.array_equal(np.asarray(cache.lengths), expected):
                raise ValueError(
                    f"{self.key}/{modality}: the {encoder.key} cache does not hold the token "
                    "count each sequence's length implies for that encoder.")

    @property
    def widths(self):
        return {m: cache.width for m, cache in self.caches.items()}

    @property
    def resolutions(self):
        """How each stream reaches the codon grid, from the encoder that fills it."""
        return {m: grid_resolution(self.encoders[m]) for m in MODALITIES}

    @property
    def labels(self):
        return self.rows[self.label_column].to_numpy()

    @property
    def n_outputs(self):
        return int(self.labels.max()) + 1 if self.task == "classification" else 1

    def split_rows(self, split):
        """Positions, into the frame and the caches alike, of one published split's rows."""
        return np.flatnonzero(self.rows[self.split_column].to_numpy() == split)

    def close(self):
        """Attempt every close and report the first failure, with later failures noted."""
        first_error = None
        for modality, cache in self.caches.items():
            try:
                cache.close()
            except BaseException as error:
                if first_error is None:
                    first_error = error
                elif hasattr(first_error, "add_note"):
                    first_error.add_note(f"Closing the {modality} cache also failed: {error}")
        if first_error is not None:
            raise first_error


class GridDataset(Dataset):
    """The required token streams and label of each row in one split."""

    def __init__(self, streams, split, modalities=None):
        self.streams = streams
        self.modalities = MODALITIES if modalities is None else tuple(modalities)
        if (not self.modalities or len(set(self.modalities)) != len(self.modalities)
                or any(m not in MODALITIES for m in self.modalities)):
            raise ValueError(f"modalities must be a nonempty selection of {MODALITIES}, "
                             f"without duplicates; got {self.modalities}")
        self.indices = streams.split_rows(split)
        labels = streams.labels[self.indices]
        self.labels = labels.astype(np.int64 if streams.task == "classification" else np.float32)
        self.codons = streams.rows["length"].to_numpy()[self.indices] // CODON_LENGTH

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = int(self.indices[i])
        # np.array copies, which a memory-mapped shard needs: torch refuses to wrap a
        # read-only array without warning that writing to it is undefined.
        return ({m: torch.from_numpy(np.array(self.streams.caches[m][row]))
                 for m in self.modalities},
                int(self.codons[i]), self.labels[i])


@dataclass
class GridBatch:
    """One padded batch: selected streams, their token counts, codons, and labels."""

    streams: dict
    tokens: dict
    codons: object
    labels: object

    def to(self, device):
        return GridBatch({m: s.to(device) for m, s in self.streams.items()},
                         {m: t.to(device) for m, t in self.tokens.items()},
                         self.codons.to(device), self.labels.to(device))


def collate(batch):
    """Pad each stream to the longest row in the batch, on its own time axis."""
    streams, codons, labels = zip(*batch)
    modalities = tuple(streams[0])
    if any(tuple(item) != modalities for item in streams):
        raise ValueError("Every row in a batch must supply the same modalities in the same order.")
    padded, counts = {}, {}
    for modality in modalities:
        rows = [item[modality] for item in streams]
        longest = max(row.shape[0] for row in rows)
        block = torch.zeros(len(rows), longest, rows[0].shape[1], dtype=torch.float32)
        for i, row in enumerate(rows):
            block[i, :row.shape[0]] = row.float()
        padded[modality] = block
        counts[modality] = torch.tensor([row.shape[0] for row in rows], dtype=torch.long)
    return GridBatch(padded, counts, torch.tensor(codons, dtype=torch.long),
                     torch.as_tensor(np.array(labels)))


def loader(streams, split, batch_size=32, shuffle=None, seed=0, modalities=None):
    """Load selected streams (all by default); only the training split is shuffled."""
    shuffle = (split == "train") if shuffle is None else shuffle
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(GridDataset(streams, split, modalities=modalities),
                      batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, generator=generator)


class BioLangFusion(nn.Module):
    """Codon grid, one fusion head, and the TextCNN prediction head."""

    def __init__(self, widths, fusion, n_outputs, channels=DEFAULT_CHANNELS,
                 out_width=SHARED_WIDTH, tconv="appendix", resolutions=None, **fusion_kwargs):
        super().__init__()
        factories = FUSIONS
        if fusion.startswith("residual_v1_"):
            from .residual_gates.panel import RESIDUAL_HEADS
            factories = RESIDUAL_HEADS
        if fusion not in factories:
            raise ValueError(f"fusion must be one of {sorted(factories)}, not {fusion!r}")
        self.fusion_name = fusion
        self.grid = CodonGrid(widths["dna"], tconv=tconv, resolutions=resolutions)
        self.fusion = factories[fusion](widths, out_width=out_width, **fusion_kwargs)
        self.head = TextCNN(self.fusion.out_width, n_outputs, channels=channels)

    def forward(self, batch):
        grid, mask = self.grid(batch.streams["dna"], batch.streams["rna"],
                               batch.streams["prot"], batch.codons, batch.tokens["dna"])
        center = getattr(self.fusion, "router_center", None)
        if center is None:
            fused, aux = self.fusion(grid, mask)
        else:
            fused, aux = self.fusion(grid, mask, router_mean=center(self.grid))
        return self.head(fused, mask), aux


class Unimodal(nn.Module):
    """One stream at its own resolution, read by the same TextCNN head."""

    def __init__(self, widths, modality, n_outputs, channels=DEFAULT_CHANNELS):
        super().__init__()
        self.modality = modality
        self.required_modalities = (modality,)
        self.fusion_name = f"unimodal:{modality}"
        self.head = TextCNN(widths[modality], n_outputs, channels=channels)

    def forward(self, batch):
        stream = batch.streams[self.modality]
        return self.head(stream, mask_of(batch.tokens[self.modality], stream.shape[1])), {}


class GriddedUnimodal(nn.Module):
    """One stream after the codon grid, read by the same TextCNN head.

    The paper does not say at what resolution its single-encoder baselines were read. The
    plain Unimodal model reads each stream as the encoder wrote it, so RNA-FM's baseline
    sees one position per nucleotide while every fused model sees RNA-FM pooled three to
    one. This variant reads the stream after the grid instead, so a unimodal baseline and a
    fusion head see the same input and differ only in the fusion. Only the selected stream
    is loaded and placed on the grid. Keep the original grid's registered layers and their
    construction order so initialization and saved optimizer/model states remain compatible.
    """

    def __init__(self, widths, modality, n_outputs, channels=DEFAULT_CHANNELS,
                 tconv="appendix", resolutions=None):
        super().__init__()
        self.modality = modality
        self.required_modalities = (modality,)
        self.fusion_name = f"unimodal-grid:{modality}"
        self.grid = CodonGrid(widths["dna"], tconv=tconv, resolutions=resolutions)
        self.head = TextCNN(widths[modality], n_outputs, channels=channels)

    def forward(self, batch):
        target = int(batch.codons.max())
        mask = mask_of(batch.codons, target)
        stream = self.grid.place(self.modality, batch.streams[self.modality], target,
                                 batch.tokens[self.modality])
        return self.head(stream * mask.unsqueeze(-1), mask), {}


def build(streams, variant, channels=DEFAULT_CHANNELS, **kwargs):
    """A model by name: a fusion head, 'unimodal:<m>' for one stream as the encoder wrote
    it, or 'unimodal-grid:<m>' for one stream after the codon grid; m is dna, rna, or prot.

    A name may end in '@<head>', such as 'concat@attention_pooling', to replace the TextCNN
    with a head from prediction_heads; without it the model is exactly what it was."""
    variant, prediction_head = split_prediction_head(variant)
    if variant.startswith("unimodal:"):
        model = Unimodal(streams.widths, variant.split(":", 1)[1], streams.n_outputs,
                         channels=channels)
    elif variant.startswith("unimodal-grid:"):
        model = GriddedUnimodal(streams.widths, variant.split(":", 1)[1], streams.n_outputs,
                                channels=channels, tconv=kwargs.get("tconv", "appendix"),
                                resolutions=streams.resolutions)
    else:
        model = BioLangFusion(streams.widths, variant, streams.n_outputs, channels=channels,
                              resolutions=streams.resolutions, **kwargs)
    if prediction_head is not None:
        from .prediction_heads import replace_head
        replace_head(model, prediction_head, channels=channels)
    return model
