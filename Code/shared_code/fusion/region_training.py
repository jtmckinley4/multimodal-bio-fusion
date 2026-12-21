"""A6 preparation, explicit model panel and strict reusable neural fits.

The notebook owns execution switches and settings. This adapter uses existing
token caches and the shared trainer; it never acquires a dataset or an encoder.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, RandomSampler

from .. import mrnabench
from . import (controlled_models, coupled_mamba, region_experiment as inputs,
               run_identity, train)
from .textcnn import TextCNN

CONTRACT = "full-transcript-region-fusion-v1"
SPLITS = ("train", "val", "test")
CORE = (("rna_only", "true"), ("concat", "true"), ("concat_mask", "true"),
        ("concat_mask", "permuted"), ("position_gate", "true"),
        ("position_gate", "permuted"), ("attention_cds", "true"),
        ("attention_cds", "permuted"), ("sequence_gate", "true"),
        ("position_control_residual", "true"), ("attention_cds_ungated", "true"),
        ("attention_cds_sequence", "true"))
OPTIONAL = (("attention_uniform", "true"), ("position_control", "true"),
            ("position_control", "permuted"))
ATTENTION_MODES = {"attention_cds": "position_sigmoid", "attention_uniform": "skip",
                   "attention_cds_ungated": "skip", "attention_cds_sequence": "sequence_sigmoid"}
LOCAL_GATES = ("position_gate", "sequence_gate")
# Mina asked on 2026-12-05 for the Coupled Mamba recurrence on half-life and translation
# efficiency as well as on the coding-sequence benchmarks. The three designs are the ones the
# Coupled Mamba reference uses, so coupled against uncoupled still isolates the coupling and
# uncoupled against the bottleneck still isolates the recurrence. Here they read two streams
# rather than three. They are declared apart from CORE and OPTIONAL so that no existing panel,
# saved inventory or fit identity changes, and they are offered on the pooled codon grid only:
# the scan is a loop over positions, and a native transcript grid is three times longer with
# nothing gained, since the two streams correspond codon by codon after pooling.
MAMBA_DESIGNS = ("coupled_mamba", "uncoupled_mamba", "mamba_bottleneck")
MAMBA = (("coupled_mamba", "true"), ("coupled_mamba", "permuted"),
         ("uncoupled_mamba", "true"), ("mamba_bottleneck", "true"))
MAMBA_GRID = "codon_pool"
MAMBA_STREAMS = ("rna", "prot")
# Mina asked on 2026-12-09, in five separate comments on the December 9 deck, for the
# recurrence at other hidden widths, state sizes and depths: "Can we try hidden width at 256
# and 512? Try state size at 64 and 128", and "Step size, number of layers, hidden". The
# defaults are the ones the implementation has always used, and each swept arm moves exactly
# one knob off them, so a difference is attributable to that knob and not to a combination.
# Her note that state 128 runs at one seed first is a scheduling rule and lives in the recipe.
MAMBA_DEFAULTS = {"d_model": coupled_mamba.D_MODEL, "d_state": coupled_mamba.D_STATE,
                  "layers": coupled_mamba.N_LAYERS}


@dataclass(frozen=True)
class MambaHyper:
    """One departure from the recurrence's default width, state size or depth.

    ``token`` names the arm in its fit key and so in its saved file name. The default
    settings carry the token ``default`` and are left out of the key entirely, so every
    fit identity written before these arms existed is unchanged.
    """

    d_model: int = coupled_mamba.D_MODEL
    d_state: int = coupled_mamba.D_STATE
    layers: int = coupled_mamba.N_LAYERS

    def __post_init__(self):
        for name in ("d_model", "d_state", "layers"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if sum(getattr(self, k) != v for k, v in MAMBA_DEFAULTS.items()) > 1:
            raise ValueError("A swept arm moves one setting, so a result can be attributed")

    @property
    def token(self):
        parts = [f"{short}{getattr(self, name)}"
                 for name, short in (("d_model", "w"), ("d_state", "s"), ("layers", "l"))
                 if getattr(self, name) != MAMBA_DEFAULTS[name]]
        return "".join(parts) or "default"

    def applies_to(self, design):
        """Whether this departure changes the named design at all.

        The bottleneck control has no Mamba layers, so state size and depth cannot reach
        it; its projections do use the hidden width. Offering an arm that cannot differ
        from its default would spend a fit to reproduce a fit we already have.
        """
        if design != "mamba_bottleneck":
            return True
        return self.d_state == MAMBA_DEFAULTS["d_state"] and self.layers == MAMBA_DEFAULTS["layers"]

    def kwargs(self):
        return {"d_model": self.d_model, "d_state": self.d_state, "layers": self.layers}


def mamba_hyper(token):
    """The departure a fit key's token names, or the defaults for ``default``."""
    for candidate in (MambaHyper(),) + MAMBA_HYPER:
        if candidate.token == token:
            return candidate
    raise ValueError(f"{token!r} is not a declared Mamba hyperparameter arm")


MAMBA_HYPER = (MambaHyper(d_model=256), MambaHyper(d_model=512),
               MambaHyper(d_state=64), MambaHyper(d_state=128),
               MambaHyper(layers=3))
HALF_LIFE_PANELS = ("focused", "expanded")
FOCUSED_NATIVE = (("rna_only", "true"), ("concat", "true"), ("concat_mask", "true"),
                  ("position_gate", "true"), ("sequence_gate", "true"),
                  ("position_control_residual", "true"), ("attention_cds", "true"),
                  ("attention_cds", "permuted"))
FOCUSED_POOLED = (("rna_only", "true"), ("attention_cds", "true"))
DIAGNOSTIC_DEFINITION = {
    "version": 2,
    "population": "test rows in saved fit order; true biological regions",
    "positions": "native bases or pooled-bin midpoint membership",
    "reduction": "mean over real positions within each transcript and region",
    "norms": "L2 over the feature axis before regional averaging; unsupported updates zero",
}


@dataclass(frozen=True)
class FitSpec:
    rna_encoder: str
    grid: str
    method: str
    mask: str
    hyper: str = "default"

    @property
    def key(self):
        if self.method == "protein_only":
            return "esm2_8m__native__protein_only"
        base = f"{self.rna_encoder}__{self.grid}__{self.method}__{self.mask}"
        # Default settings add nothing to the key, so every fit identity saved before the
        # swept arms existed still reads and writes under the name it always had.
        return base if self.hyper == "default" else f"{base}__{self.hyper}"


def fit_panel(*, include_optional=False, panel_scope=None, include_mamba=False,
              include_mamba_hyper=False):
    """The declared specs. ``include_mamba`` adds the recurrence designs on the pooled grid.

    The Mamba arms are additional rather than part of any existing panel: a run that does not
    ask for them sees exactly the panel it saw before they were written.
    """
    if include_mamba_hyper and not include_mamba:
        raise ValueError("The swept recurrence arms extend the Mamba panel, so ask for both")
    if panel_scope is not None and (panel_scope not in HALF_LIFE_PANELS or include_optional
                                    or include_mamba):
        raise ValueError("Select a declared half-life panel without optional or Mamba fits")
    arms = CORE + OPTIONAL if include_optional else CORE
    paired = tuple(FitSpec(encoder, grid, method, mask)
                 for encoder in ("rnafm", "rinalmo") for grid in ("native", "codon_pool")
                 for method, mask in arms)
    if include_mamba:
        paired += tuple(FitSpec(encoder, MAMBA_GRID, method, mask)
                        for encoder in ("rnafm", "rinalmo") for method, mask in MAMBA)
    if include_mamba_hyper:
        # Swept arms are offered on the unpermuted designs only: the permuted mask is a
        # control for the region indicator, not a second axis to vary capacity along.
        paired += tuple(
            FitSpec(encoder, MAMBA_GRID, method, "true", setting.token)
            for encoder in ("rnafm", "rinalmo") for setting in MAMBA_HYPER
            for method, mask in MAMBA if mask == "true" and setting.applies_to(method))
    if panel_scope == "focused":
        paired = tuple(spec for spec in paired if spec.rna_encoder == "rnafm" and
                       (spec.method, spec.mask) in
                       (FOCUSED_NATIVE if spec.grid == "native" else FOCUSED_POOLED))
    # One native protein single per dataset/seed, independent of RNA/grid choices.
    return (*paired, FitSpec("none", "native", "protein_only", "none"))


def required_encoders(spec):
    if spec.method == "protein_only":
        return ("esm2_8m",)
    return (spec.rna_encoder,) if spec.method == "rna_only" else (spec.rna_encoder, "esm2_8m")


def _interval(cohort, recipient, donor):
    source, target = cohort.layouts[donor], cohort.layouts[recipient]
    # Integer arithmetic makes endpoint rounding reproducible across platforms.
    start = source.cds_start * target.sequence_length // source.sequence_length
    end = (source.cds_end * target.sequence_length + source.sequence_length - 1) // source.sequence_length
    return [start, end]


def prepare_study(cohort, *, split_seed, mask_seed):
    """Split recorded homology/gene groups and assign within-partition mask donors."""
    inputs._check_cohort(cohort)
    if cohort.identity["grouping"] != "homology" or cohort.identity["unmapped_gene_policy"] != "gene":
        raise ValueError("A6 requires the homology map and explicit gene grouping for unmapped rows")
    if split_seed != 42 or type(split_seed) is not int or type(mask_seed) is not int or mask_seed < 0:
        raise ValueError("Use agreed split seed 42 and an explicit nonnegative mask seed")
    split = mrnabench.grouped_split(cohort.groups, seed=split_seed, ratios=(.70, .15, .15))
    positions = {name: indices.tolist() for name, indices in zip(SPLITS, split)}
    donors = list(range(len(cohort.frame)))
    rng = np.random.default_rng(mask_seed)
    for name in SPLITS:
        members = np.asarray(positions[name])
        if len(members) < 2:
            raise ValueError(f"{name} needs at least two rows for a within-partition mask control")
        order = rng.permutation(members)
        for recipient, donor in zip(order, np.roll(order, 1)):
            donors[int(recipient)] = int(donor)
    record = {"schema": CONTRACT, "cohort": cohort.identity, "split_seed": split_seed,
              "ratios": [.70, .15, .15], "positions": positions, "mask_seed": mask_seed,
              "mask_rule": "within-partition seeded cyclic donor permutation; normalized CDS endpoints; floor-start ceil-end; pooled-bin midpoint",
              "donor_positions": donors,
              "permuted_intervals": [_interval(cohort, row, donor) for row, donor in enumerate(donors)]}
    record["sha256"] = inputs._digest(record)
    return validate_preparation(cohort, record)


def validate_preparation(cohort, record):
    inputs._check_cohort(cohort)
    content = {key: value for key, value in record.items() if key != "sha256"}
    if (record.get("schema") != CONTRACT or record.get("cohort") != cohort.identity
            or record.get("sha256") != inputs._digest(content) or record.get("split_seed") != 42
            or record.get("ratios") != [.70, .15, .15] or set(record.get("positions", {})) != set(SPLITS)):
        raise ValueError("Preparation identity or agreed protocol differs")
    seen, groups, sequences = set(), {}, {}
    donors = record["donor_positions"]
    if len(donors) != len(cohort.frame) or len(record["permuted_intervals"]) != len(donors):
        raise ValueError("Donor mapping must cover the complete cohort")
    for name in SPLITS:
        indices = record["positions"][name]
        if (len(indices) < 2 or any(type(i) is not int or not 0 <= i < len(cohort.frame) for i in indices)
                or len(set(indices)) != len(indices) or seen & set(indices)):
            raise ValueError("Invalid, repeated, overlapping or too-small split positions")
        seen.update(indices)
        groups[name] = set(cohort.groups[indices])
        sequences[name] = set(cohort.frame.iloc[indices]["sequence"])
        selected = [donors[i] for i in indices]
        if set(selected) != set(indices) or len(set(selected)) != len(selected):
            raise ValueError("Mask donors must form a permutation within their own partition")
        for row, donor in zip(indices, selected):
            if row == donor or record["permuted_intervals"][row] != _interval(cohort, row, donor):
                raise ValueError("Donor identity or normalized interval mapping differs")
    if seen != set(range(len(cohort.frame))):
        raise ValueError("Split positions do not cover every eligible transcript")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if groups[a] & groups[b] or sequences[a] & sequences[b]:
            raise ValueError(f"Recorded group or exact-sequence overlap in {a}/{b}; inspect the source mapping")
    return record


def publish_preparation(path, record):
    """Publish once; do not replace existing cohort, split or donor evidence."""
    inputs._publish_once(Path(path), record)


def read_preparation(path, cohort=None):
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if (record.get("schema") != CONTRACT or record.get("sha256") != inputs._digest(
            {key: value for key, value in record.items() if key != "sha256"})):
        raise ValueError("Saved preparation schema or content hash is invalid")
    return validate_preparation(cohort, record) if cohort is not None else record


def _settings(settings):
    required = {"projection_width", "scorer_width", "n_heads", "dropout", "projection_activation",
                "projection_norm", "update_norm", "control_bottleneck"}
    if set(settings) != required:
        raise ValueError(f"Declare exactly the A6 architecture settings: {sorted(required)}")
    if settings["projection_activation"] != "tanh" or settings["projection_norm"] != "none":
        raise ValueError("A6 retains tanh projections without projection normalization")
    if settings["update_norm"] not in ("none", "layer"):
        raise ValueError("Choose the attention update normalization explicitly")
    # scorer_width is retained in saved configurations; joint affine gates do not use it.
    for key in ("projection_width", "scorer_width", "n_heads", "control_bottleneck"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be positive")
    if settings["projection_width"] % settings["n_heads"] or not 0 <= settings["dropout"] < 1:
        raise ValueError("Invalid attention width, heads or dropout")
    return dict(settings)


class RegionModel(nn.Module):
    """A–E feature operations with one shared TextCNN output width.

    D applies joint RNA/protein affine sigmoid gates before C's concatenation,
    explicit mask and mixer. Retaining that readout is our controlled adaptation;
    it is not the literal weighted sum in Mina A4. E uses the A5 RNA skip path.
    """

    def __init__(self, widths, method, settings, channels, hyper="default"):
        super().__init__()
        settings = _settings(settings)
        if method not in ({name for name, _ in CORE + OPTIONAL + MAMBA}
                          | {"protein_only"}):
            raise ValueError("Unknown A6 method")
        self.method, self.width = method, settings["projection_width"]
        self.collect_norms = False
        self.head = TextCNN(self.width, 1, channels=channels)
        if method in MAMBA_DESIGNS:
            # The recurrence replaces the projections and the mixer, not the readout: its
            # output is the same shared width the TextCNN reads from every other method. The
            # region indicator is kept as its own input to the final mix, as in concat_mask,
            # so the head is still told which positions are coding.
            setting = mamba_hyper(hyper)
            if not setting.applies_to(method):
                raise ValueError(f"{setting.token} cannot change {method}, so it is not an arm")
            self.fusion = coupled_mamba.DESIGNS[method](
                widths, out_width=self.width, modalities=MAMBA_STREAMS,
                **({k: v for k, v in setting.kwargs().items() if k != "layers"}
                   if method == "mamba_bottleneck" else setting.kwargs()))
            self.mix = nn.Linear(self.width + 1, self.width)
            return
        if method in ATTENTION_MODES:
            # Legacy key attention_uniform means ungated learned attention:
            # update coefficients are one; token-attention weights still learn.
            self.attention = controlled_models.AnchorAttentionFusion(
                widths, anchor="rna", mode=ATTENTION_MODES[method],
                **{key: settings[key] for key in ("projection_width", "scorer_width", "n_heads",
                                                "dropout", "projection_activation", "projection_norm", "update_norm")})
            return
        names = (("prot",) if method == "protein_only" else
                 ("rna",) if method == "rna_only" else ("rna", "prot"))
        self.project = nn.ModuleDict({name: nn.Sequential(nn.Linear(widths[name], self.width), nn.Tanh())
                                      for name in names})
        if method in ("rna_only", "protein_only"):
            return
        self.with_mask = method != "concat"
        joined_width = 2 * self.width + int(self.with_mask)
        if method == "position_control":
            rank = settings["control_bottleneck"]
            self.mix = nn.Sequential(nn.Linear(joined_width, rank), nn.Linear(rank, self.width))
        else:
            self.mix = nn.Linear(joined_width, self.width)
        if method in LOCAL_GATES:
            self.gate = nn.ModuleDict({m: nn.Linear(2 * self.width, 1) for m in names})
        if method == "position_control_residual":
            # Full-width bypass; only the affine adjustment is rank one.
            self.adjust_down = nn.Linear(2 * self.width, 1)
            self.adjust_up = nn.Linear(1, 2 * self.width, bias=False)
            nn.init.zeros_(self.adjust_up.weight)

    def features(self, batch):
        if self.method in MAMBA_DESIGNS:
            real = batch.masks["rna"]
            coding = batch.region & batch.masks["prot"]
            streams = {"rna": batch.streams["rna"].masked_fill(~real.unsqueeze(-1), 0),
                       "prot": batch.streams["prot"].masked_fill(~coding.unsqueeze(-1), 0)}
            fused, _ = self.fusion(streams, real)
            joined = torch.cat((fused, batch.region.to(fused.dtype).unsqueeze(-1)), dim=-1)
            features = self.mix(joined).masked_fill(~real.unsqueeze(-1), 0)
            aux = {"fused_norm": features.detach().norm(dim=-1)} if self.collect_norms else {}
            return features, real, aux
        if self.method == "protein_only":
            valid = batch.masks["prot"]
            features = self.project["prot"](batch.streams["prot"]).masked_fill(~valid.unsqueeze(-1), 0)
            return features, valid, {}
        real = batch.masks["rna"]
        if self.method in ATTENTION_MODES:
            allowed = ({"prot": batch.region & batch.masks["prot"]}
                       if self.method != "attention_uniform" else None)
            self.attention.collect_norms = self.collect_norms
            features, aux = self.attention(batch.streams, batch.masks, availability=allowed)
            return features.masked_fill(~real.unsqueeze(-1), 0), real, aux
        rna = self.project["rna"](batch.streams["rna"]).masked_fill(~real.unsqueeze(-1), 0)
        if self.method == "rna_only":
            aux = {"fused_norm": rna.detach().norm(dim=-1)} if self.collect_norms else {}
            return rna, real, aux
        protein = self.project["prot"](batch.streams["prot"])
        protein = protein.masked_fill(~batch.masks["prot"].unsqueeze(-1), 0)
        aux = {}
        if self.method in LOCAL_GATES:
            projected = {"rna": rna, "prot": protein}
            joint = torch.cat((rna, protein), dim=-1)
            if self.method == "sequence_gate":
                joint = controlled_models.masked_summary(joint, real, reduction="mean")[:, None, :]
            gates = {name: torch.sigmoid(self.gate[name](joint)).squeeze(-1) for name in projected}
            gates = {name: value.expand_as(real) for name, value in gates.items()}
            gates["rna"] = gates["rna"].masked_fill(~real, 0)
            gates["prot"] = gates["prot"].masked_fill(~(batch.region & batch.masks["prot"]), 0)
            rna, protein = rna * gates["rna"].unsqueeze(-1), protein * gates["prot"].unsqueeze(-1)
            aux = {"gates": torch.stack([gates["rna"], gates["prot"]], -1),
                   "gate_kind": ("region_position_sigmoid" if self.method == "position_gate"
                                 else "region_sequence_sigmoid"), "gate_modalities": ("rna", "prot")}
            if self.collect_norms:
                norms = torch.stack([value.detach().norm(dim=-1) for value in projected.values()], -1)
                aux.update(feature_norms=norms, contribution_norms=norms * aux["gates"].detach())
        if self.method == "position_control_residual":
            joint = torch.cat((rna, protein), dim=-1)
            adjusted = .5 * joint + self.adjust_up(self.adjust_down(joint))
            rna, protein = adjusted.split(self.width, dim=-1)
            rna = rna.masked_fill(~real.unsqueeze(-1), 0)
            protein = protein.masked_fill(~(batch.region & batch.masks["prot"]).unsqueeze(-1), 0)
        pieces = [rna, protein]
        if self.with_mask:
            pieces.append(batch.region.to(rna.dtype).unsqueeze(-1))
        features = self.mix(torch.cat(pieces, dim=-1)).masked_fill(~real.unsqueeze(-1), 0)
        if self.collect_norms:
            aux["fused_norm"] = features.detach().norm(dim=-1)
        return features, real, aux

    def forward(self, batch):
        features, mask, aux = self.features(batch)
        return self.head(features, mask), aux


@dataclass
class RegionStreams:
    cohort: inputs.RegionCohort
    caches: inputs.RegionCaches
    preparation: dict
    spec: FitSpec

    @property
    def key(self):
        return self.cohort.dataset_key

    task = "regression"

    @property
    def widths(self):
        if self.spec.method == "protein_only":
            return {"prot": self.caches.caches["esm2_8m"].width}
        keys = {"rna": self.spec.rna_encoder}
        if self.spec.method != "rna_only":
            keys["prot"] = "esm2_8m"
        return {name: self.caches.caches[key].width for name, key in keys.items()}


def regression_collate(rows):
    batch = inputs.collate_region_rows(rows)
    if batch.labels.shape[1:] != (1,):
        raise ValueError("A6 requires one scalar target per transcript")
    batch.labels = batch.labels[:, 0]
    return batch


class NativeProteinDataset(Dataset):
    """Read native protein residues on the common cohort, without RNA coordinates."""

    def __init__(self, cohort, caches, indices):
        if ("esm2_8m" not in caches.caches or
                caches.plans["esm2_8m"].identity["cohort_sha256"] != cohort.identity["sha256"]):
            raise ValueError("Protein cache must belong to the common ordered cohort")
        self.cohort, self.caches = cohort, caches
        self.indices = np.asarray(indices, dtype=np.int64)
        if (self.indices.ndim != 1 or len(set(self.indices)) != len(self.indices)
                or np.any(self.indices < 0) or np.any(self.indices >= len(cohort.frame))):
            raise ValueError("Protein dataset requires unique valid cohort positions")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        row = int(self.indices[item])
        length = len(self.cohort.layouts[row].protein)
        return (self.caches.row_features("esm2_8m", row, length),
                self.cohort.labels[row, 0], self.cohort.row_ids[row])


def protein_collate(rows):
    """Pad native residues only; no RNA lengths, region flags or RNA features."""
    if not rows:
        raise ValueError("Cannot collate an empty protein batch")
    lengths = torch.tensor([len(features) for features, _, _ in rows])
    if torch.any(lengths < 1):
        raise ValueError("The matched cohort requires at least one protein residue")
    width, longest = rows[0][0].shape[1], int(lengths.max())
    values = torch.zeros(len(rows), longest, width, dtype=torch.float32)
    valid = torch.arange(longest)[None, :] < lengths[:, None]
    for index, (features, _, _) in enumerate(rows):
        if features.shape != (int(lengths[index]), width) or not np.isfinite(features).all():
            raise ValueError("Protein residues must have finite features with a common width")
        values[index, :lengths[index]] = torch.as_tensor(features, dtype=torch.float32)
    labels = torch.tensor([row[1] for row in rows], dtype=torch.float32)
    if not torch.isfinite(labels).all():
        raise ValueError("Protein targets must be finite")
    # Empty coordinates keep this existing batch container portable; the model
    # uses only prot and its validity mask. Region diagnostics do not apply.
    return inputs.RegionBatch({"prot": values}, {"prot": valid}, torch.zeros_like(valid),
                              lengths, labels, tuple(row[2] for row in rows), ())


def make_loaders(streams, config):
    """Validate a direct call, then build loaders without rehashing each partition."""
    validate_preparation(streams.cohort, streams.preparation)
    return _make_loaders(streams, config)


def _make_loaders(streams, config):
    """Internal path after this operation has validated the shared cohort once."""
    result = {}
    for name in SPLITS:
        protein_only = streams.spec.method == "protein_only"
        if protein_only:
            dataset = NativeProteinDataset(streams.cohort, streams.caches, streams.preparation["positions"][name])
        else:
            dataset = inputs.RegionDataset._from_validated_cohort(
                streams.cohort, streams.caches, rna_encoder=streams.spec.rna_encoder, grid=streams.spec.grid,
                indices=streams.preparation["positions"][name], include_protein=streams.spec.method != "rna_only",
                region_intervals=(streams.preparation["permuted_intervals"] if streams.spec.mask == "permuted" else None))
        result[name] = DataLoader(dataset, batch_size=config.batch_size, shuffle=name == "train",
                                  generator=torch.Generator().manual_seed(config.seed), num_workers=0,
                                  collate_fn=protein_collate if protein_only else regression_collate)
    return result


def build_model(streams, variant, config, *, settings):
    _validate_model_request(streams, variant, config)
    return RegionModel(streams.widths, variant, settings, config.channels, streams.spec.hyper)


def _validate_model_request(streams, variant, config):
    if (streams.spec not in fit_panel(include_optional=True) + fit_panel(include_mamba=True, include_mamba_hyper=True) or
            variant != streams.spec.method or config.entropy_lambda != 0
            or type(config.channels) is not int or config.channels != 100):
        raise ValueError("A6 requires its declared method, no entropy and the common 100-channel head")
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("A6 uses float32 predictor parameters")


def _parameter_counts(streams, config, settings):
    """Count declared layers without allocating a model merely to reuse a result.

    Tests compare this arithmetic against every actual A6 model. These counts
    remain descriptive metadata; they do not establish matched capacity.
    """
    _validate_model_request(streams, streams.spec.method, config)
    width, channels, method = settings["projection_width"], config.channels, streams.spec.method
    prediction = sum(channels * (width * kernel + 1) for kernel in (3, 4, 5)) + channels * 3 + 1
    if method in MAMBA_DESIGNS:
        # The recurrence's own count, plus the mix that reads the region indicator with it.
        setting = mamba_hyper(streams.spec.hyper)
        fusion = coupled_mamba.declared_parameters(
            method, streams.widths, out_width=width, modalities=MAMBA_STREAMS,
            **({k: v for k, v in setting.kwargs().items() if k != "layers"}
               if method == "mamba_bottleneck" else setting.kwargs()))["total"]
        fusion += (width + 1 + 1) * width
        return {"total": prediction + fusion, "prediction": prediction}
    fusion = sum((value + 1) * width for value in streams.widths.values())
    if method in ATTENTION_MODES:
        fusion += 4 * width * width + 4 * width  # Q/K/V and output projections, with biases.
        fusion += 2 * width if settings["update_norm"] == "layer" else 0
        fusion += 2 * width + 1 if ATTENTION_MODES[method].endswith("sigmoid") else 0
    elif method not in ("rna_only", "protein_only"):
        joined = 2 * width + int(method != "concat")
        if method == "position_control":
            rank = settings["control_bottleneck"]
            fusion += (joined + 1) * rank + (rank + 1) * width
        else:
            fusion += (joined + 1) * width
        if method in LOCAL_GATES:
            fusion += 2 * (2 * width + 1)
        if method == "position_control_residual":
            fusion += 4 * width + 1  # (2d -> 1 with bias) + (1 -> 2d without bias).
    return {"total": prediction + fusion, "prediction": prediction}


def half_life_slice_size(spec):
    """Use the same GPU slicing for native attention in both half-life panels."""
    if (spec.rna_encoder in ("rnafm", "rinalmo") and spec.grid == "native"
            and spec.method in ATTENTION_MODES and (spec.method, spec.mask) in CORE):
        return 4
    return None


def validate_batch_slice_size(dataset_key, spec, config, batch_slice_size):
    """Restrict GPU slicing to native attention in the human half-life protocol."""
    if batch_slice_size is None:
        return
    if (type(batch_slice_size) is not int or batch_slice_size != half_life_slice_size(spec)
            or dataset_key != "rnahl-human"
            or type(config.seed) is not int or config.seed not in (0, 1, 2)
            or type(config.batch_size) is not int or config.batch_size != 32):
        raise ValueError("A6 batch slicing requires size 4, batch size 32, and the "
                         "rnahl-human native core attention protocol")


def _loader_record(config, *, batch_slice_size=None):
    """The existing fixed DataLoader contract, checked against constructed loaders."""
    if (type(config.batch_size) is not int or config.batch_size < 1
            or type(config.seed) is not int or config.seed < 0):
        raise ValueError("Loader batch size and seed require positive/nonnegative integers")
    def generator_contract(cls):
        return {"type": f"{cls.__module__}.{cls.__qualname__}", "fields": ["generator"]}

    recovery = {name: {"loader": generator_contract(DataLoader)} for name in SPLITS}
    for name in ("sampler", "batch_sampler.sampler"):
        recovery["train"][name] = generator_contract(RandomSampler)
    record = {"kind": "custom", "batch_size": config.batch_size, "seed": config.seed,
              "num_workers": 0, "implementation": f"{__name__}.make_loaders", "recovery": recovery}
    if batch_slice_size is not None:
        record["batch_slice_size"] = batch_slice_size
    return record


def make_identity(streams, config, settings, loaders, cache_records, *, batch_slice_size=None):
    """Validate a standalone request, including its actual loader contracts."""
    validate_preparation(streams.cohort, streams.preparation)
    identity = _make_identity(streams, config, settings, cache_records, batch_slice_size=batch_slice_size)
    validate_loaders(streams, config, loaders)
    run_identity.validate_loaders(identity, loaders)
    return identity


def _make_identity(streams, config, settings, cache_records, *, batch_slice_size=None):
    """Build identity after this operation's cohort/preparation boundary check."""
    if streams.spec not in fit_panel(include_optional=True) + fit_panel(include_mamba=True, include_mamba_hyper=True):
        raise ValueError("Fit is outside the declared A6 panel")
    validate_batch_slice_size(streams.key, streams.spec, config, batch_slice_size)
    settings = _settings(settings)
    required = set(required_encoders(streams.spec))
    if set(cache_records) != required:
        raise ValueError("Cache evidence must identify exactly the streams this fit uses")
    for key, record in cache_records.items():
        if (key not in streams.caches.caches or key not in streams.caches.plans
                or streams.caches.plans[key].identity["cohort_sha256"] != streams.cohort.identity["sha256"]
                or record["input_sha256"] != streams.caches.plans[key].identity["input_sha256"]
                or record["width"] != streams.caches.caches[key].width):
            raise ValueError("Cache evidence differs from the planned ordered windows")
    labels = streams.cohort.labels[:, 0].astype(np.float32)
    positions = streams.preparation["positions"]
    inputs_record = {"cohort_sha256": streams.cohort.identity["sha256"],
                     "preparation_sha256": streams.preparation["sha256"],
                     "spec": asdict(streams.spec), "encoders": cache_records,
                     "chunks": {key: streams.caches.plans[key].identity for key in required},
                     "targets": {"task": "regression", **run_identity.array_record(labels)},
                     "splits": {name: run_identity.array_record(positions[name], np.int64) for name in SPLITS},
                     "split_targets": {name: run_identity.array_record(labels[positions[name]]) for name in SPLITS}}
    counts = _parameter_counts(streams, config, settings)
    from . import region_inputs, textcnn
    sources = {Path(module.__file__).name: tokens_sha(module.__file__) for module in
               (inputs, region_inputs, controlled_models, train, textcnn)}
    sources[Path(__file__).name] = tokens_sha(__file__)
    model_record = {"contract": CONTRACT, "builder": f"{__name__}.build_model", "settings": settings,
                    "widths": streams.widths, "parameter_counts": counts, "implementation_sha256": sources,
                    "numerics": {"parameters": "float32", "inputs": "float32", "amp": False},
                    "textcnn": {"kernels": [3, 4, 5], "channels": 100, "dropout": .2}}
    if streams.spec.method in LOCAL_GATES + ("attention_cds", "attention_cds_sequence"):
        model_record["gate"] = {
            "scorer": "affine_sigmoid", "scorer_width_active": False,
            "input": ("joint_projected_rna_protein" if streams.spec.method in LOCAL_GATES
                      else "anchor_and_all_auxiliary_updates"),
            "readout": ("gated_concat_mask_mixer" if streams.spec.method in LOCAL_GATES
                        else "anchor_plus_gated_updates"),
        }
    if streams.spec.method in ("sequence_gate", "attention_cds_sequence"):
        model_record["gate"]["resolution"] = "masked_mean_joint_features_then_broadcast"
    if streams.spec.method == "position_control_residual":
        model_record["control"] = {"operation": "half_concat_plus_rank_one_affine_update",
                                   "adjustment_parameters": 4 * settings["projection_width"] + 1,
                                   "up_bias": False, "up_initialization": "zero",
                                   "masks_reapplied": "rna_validity_and_region_intersect_protein_availability"}
    if streams.spec.method == "protein_only":
        model_record["input_policy"] = "native_protein_residues_only_on_common_cohort"
    loader = _loader_record(config, batch_slice_size=batch_slice_size)
    identity = run_identity.make_identity(benchmark=streams.key, variant=streams.spec.method, config=config,
                                          inputs=inputs_record, model=model_record, loader=loader)
    return identity


def tokens_sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def validate_loaders(streams, config, loaders):
    if set(loaders) != set(SPLITS):
        raise ValueError("All three loaders are required")
    for name, loader in loaders.items():
        expected = streams.preparation["positions"][name]
        dataset = loader.dataset
        protein_only = streams.spec.method == "protein_only"
        expected_type = NativeProteinDataset if protein_only else inputs.RegionDataset
        expected_collate = protein_collate if protein_only else regression_collate
        if (type(dataset) is not expected_type or dataset.cohort is not streams.cohort
                or dataset.caches is not streams.caches or dataset.indices.tolist() != expected
                or loader.batch_size != config.batch_size or loader.num_workers != 0
                or loader.collate_fn is not expected_collate or loader.drop_last):
            raise ValueError(f"{name}: loader differs from declared rows, inputs or batch settings")
        desired = streams.preparation["permuted_intervals"] if streams.spec.mask == "permuted" else None
        if not protein_only:
            if (dataset.rna_encoder != streams.spec.rna_encoder or dataset.grid != streams.spec.grid
                    or dataset.include_protein != (streams.spec.method != "rna_only")
                    or dataset.region_intervals != desired):
                raise ValueError("Loader region-mask policy or declared input differs")
        expected_sampler = "RandomSampler" if name == "train" else "SequentialSampler"
        if type(loader.sampler).__name__ != expected_sampler or loader.generator.initial_seed() != config.seed:
            raise ValueError("Loader ordering or random seed differs")


def read_fit(path, *, expected_identity=None, preparation=None):
    result = train.Result.load(path)
    identity = run_identity.validate_identity(result.extra_fields.get("identity"), config=result.config,
                                              benchmark=result.benchmark, variant=result.variant)
    if identity["model"].get("contract") != CONTRACT or (expected_identity is not None and identity != expected_identity):
        raise ValueError("Saved fit belongs to a different region experiment")
    if any(type(identity["loader"].get(key)) is not int
           or identity["loader"][key] != result.config.get(key) for key in ("seed", "batch_size")):
        raise ValueError("Saved loader seed or batch size differs from the fit configuration")
    if preparation is not None and identity["inputs"]["preparation_sha256"] != preparation["sha256"]:
        raise ValueError("Saved fit uses different cohort/splits/mask donors")
    if preparation is not None:
        if identity["inputs"]["cohort_sha256"] != preparation["cohort"]["sha256"]:
            raise ValueError("Saved fit cohort differs from prepared input evidence")
        for name in SPLITS:
            if identity["inputs"]["splits"][name] != run_identity.array_record(preparation["positions"][name], np.int64):
                raise ValueError("Saved fit row assignment differs from the prepared partition")
    count = identity["inputs"]["splits"]["test"]["shape"][0]
    truth, prediction = np.asarray(result.test_truth), np.asarray(result.test_prediction)
    if (truth.shape != (count,) or prediction.shape != (count,)
            or not np.isfinite(truth).all() or not np.isfinite(prediction).all()
            or type(result.epochs) is not int or result.epochs < 1
            or type(result.best_epoch) is not int or not 0 <= result.best_epoch < result.epochs
            or any(type(value) not in (int, float) or not np.isfinite(value)
                   for value in (result.val_score, result.test_score))):
        raise ValueError("Saved fit lacks complete valid predictions or epoch evidence")
    if run_identity.array_record(truth, np.float32) != identity["inputs"]["split_targets"]["test"]:
        raise ValueError("Saved test targets differ from identified rows")
    return result


def run_fit(streams, config, settings, output_dir, device, *, producer, log=print,
            batch_slice_size=None):
    """Reuse exact completed results or train once with checkpoint/RNG recovery."""
    validate_batch_slice_size(streams.key, streams.spec, config, batch_slice_size)
    validate_preparation(streams.cohort, streams.preparation)
    records = {key: run_identity.cache_record(streams.caches.caches[key].cache_dir)
               for key in required_encoders(streams.spec)}
    identity = _make_identity(streams, config, settings, records, batch_slice_size=batch_slice_size)
    destination = Path(output_dir) / streams.spec.key
    path = destination / f"seed{config.seed}.json"
    if path.exists():
        return read_fit(path, expected_identity=identity)
    if not isinstance(producer, dict) or not producer:
        raise ValueError("New fits require explicit execution producer metadata")
    loaders = _make_loaders(streams, config)
    validate_loaders(streams, config, loaders)
    run_identity.validate_loaders(identity, loaders)
    execution = {} if batch_slice_size is None else {"batch_slice_size": batch_slice_size}
    train.run(streams, streams.spec.method, config, device, destination, log=log,
              require_predictions=True, builder=build_model, loaders=loaders, tag=f"seed{config.seed}",
              run_identity=identity, producer=producer, settings=settings, **execution)
    return read_fit(path, expected_identity=identity)


def saved_inventory(root, *, dataset_key, seeds=(0, 1, 2), include_optional=False, panel_scope=None):
    """Read saved JSON records only; missing work is reported, never computed."""
    root = Path(root) / dataset_key
    path = root / "preparation.json"
    preparation = read_preparation(path) if path.is_file() else None
    rows = []
    for spec in fit_panel(include_optional=include_optional, panel_scope=panel_scope):
        for seed in seeds:
            path = root / "fits" / spec.key / f"seed{seed}.json"
            row = {**asdict(spec), "seed": seed, "path": str(path), "status": "missing"}
            if path.exists():
                try:
                    if preparation is None:
                        raise ValueError("Saved preparation evidence is missing")
                    result = read_fit(path, preparation=preparation)
                    if result.config["seed"] != seed or result.extra_fields["identity"]["inputs"]["spec"] != asdict(spec):
                        raise ValueError("Result path and identified fit differ")
                    if panel_scope is not None:
                        observed_slice = result.extra_fields["identity"]["loader"].get("batch_slice_size")
                        if observed_slice != half_life_slice_size(spec) or result.config["batch_size"] != 32:
                            raise ValueError("Saved fit differs from the matched half-life batching policy")
                    row.update(status="complete", validation=result.val_score, test=result.test_score,
                               epochs=result.epochs, seconds=result.seconds)
                except (OSError, ValueError, KeyError, TypeError) as error:
                    row.update(status="incompatible", issue=str(error))
            rows.append(row)
    return rows


def read_diagnostics(fit_path):
    """Read v2, or legacy v1 if absent, using only diagnostic and source-fit JSON.

    V2 checks its content digest and binding to the unchanged fit. V1 never had a
    content digest: its structural/source checks are reported separately, and no
    norm fields are inferred. This function never loads weights/caches or infers.
    A corrupt v2 is an error, not permission to fall back to an older record.
    """
    fit_path = Path(fit_path)
    path = fit_path.with_name(f"{fit_path.stem}.diagnostics-v2.json")
    version = 2
    if not path.is_file():
        path, version = fit_path.with_name(f"{fit_path.stem}.diagnostics.json"), 1
    if not path.is_file():
        return None
    saved = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(saved, dict) or saved.get("schema") != f"region-diagnostics.v{version}":
        raise ValueError("Saved diagnostic schema differs from its versioned destination")
    if version == 2:
        actual = inputs._digest({key: value for key, value in saved.items() if key != "sha256"})
        if saved.get("sha256") != actual:
            raise ValueError("Saved diagnostic content hash is invalid")
    result = read_fit(fit_path)
    context = saved.get("context", {})
    artifact = result.extra_fields.get("model_artifact", {})
    if (not artifact.get("sha256") or context.get("fit_sha256") != tokens_sha(fit_path)
            or context.get("identity") != result.extra_fields["identity"]
            or context.get("weights_sha256") != artifact["sha256"]):
        raise ValueError("Saved diagnostics are not bound to the unchanged source fit")
    if version == 2:
        sources = context.get("implementation_sha256", {})
        if (context.get("diagnostic_definition") != DIAGNOSTIC_DEFINITION
                or not isinstance(sources, dict) or not sources
                or any(not isinstance(value, str) or len(value) != 64
                       or any(c not in "0123456789abcdef" for c in value) for value in sources.values())):
            raise ValueError("Saved diagnostic definition or implementation identity is invalid")
    rows = saved.get("rows")
    if (not isinstance(rows, list) or len(rows) != len(result.test_truth)
            or not isinstance(saved.get("producer"), dict) or not saved["producer"]):
        raise ValueError("Saved diagnostics lack complete rows or producer evidence")
    required = {"fused_norm"}
    if result.variant in LOCAL_GATES:
        required |= {"gates", "feature_norms", "contribution_norms"}
    elif result.variant in ATTENTION_MODES:
        required |= {"anchor_norm", "raw_update_norms", "update_norms", "update_weights"}
        if ATTENTION_MODES[result.variant].endswith("sigmoid"):
            required.add("gates")
    row_ids = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("row_id"), str) or not row["row_id"]:
            raise ValueError("Saved diagnostic row identity is invalid")
        row_ids.append(row["row_id"])
        regions = row.get("regions", {})
        if (type(row.get("positions")) is not int or row["positions"] < 1
                or set(regions) != {"utr5", "cds", "utr3"}):
            raise ValueError("Saved diagnostic region coverage is invalid")
        for values in regions.values():
            count = values.get("positions")
            if type(count) is not int or count < 0:
                raise ValueError("Saved diagnostic region position count is invalid")
            if version == 2 and not required.issubset(values):
                raise ValueError("Saved diagnostic norm fields are incomplete")
            for name, value in values.items():
                if name == "positions":
                    continue
                if count == 0 and value is None:
                    continue
                if count == 0 or value is None or not np.isfinite(np.asarray(value, dtype=float)).all():
                    raise ValueError("Saved diagnostic values are missing or nonfinite")
        if sum(value["positions"] for value in regions.values()) != row["positions"]:
            raise ValueError("Saved diagnostic region counts do not cover the row")
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("Saved diagnostic row identities are duplicated")
    return {"path": str(path), "record": saved, "version": version,
            "norm_status": "present" if version == 2 else "legacy_unavailable",
            "integrity": ("record_sha256_and_fit_binding" if version == 2
                          else "legacy_structure_and_fit_binding")}


def collect_diagnostics(streams, config, settings, output_dir, device, *, producer):
    """Summarize gates by true biological region from verified best weights only.

    Position means are per transcript; they are descriptive, not causal importance.
    The permuted control never changes the biological regions used for this report.
    The expected identity requires the original unsliced execution mode.
    """
    if streams.spec.method == "protein_only":
        raise ValueError("Native protein-only has no RNA-region diagnostic; use its saved predictions")
    validate_preparation(streams.cohort, streams.preparation)
    records = {key: run_identity.cache_record(streams.caches.caches[key].cache_dir)
               for key in required_encoders(streams.spec)}
    identity = _make_identity(streams, config, settings, records)
    fit_path = Path(output_dir) / streams.spec.key / f"seed{config.seed}.json"
    result = read_fit(fit_path, expected_identity=identity)
    artifact = result.extra_fields.get("model_artifact", {})
    filename = artifact.get("file", "")
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise ValueError("Completed fit does not identify safe best-weight evidence")
    weights = fit_path.parent / filename
    if tokens_sha(weights) != artifact.get("sha256") or weights.stat().st_size != artifact.get("size_bytes"):
        raise ValueError("Completed weights changed; diagnostics never retrain")
    context = {"fit_sha256": tokens_sha(fit_path), "weights_sha256": artifact["sha256"],
               "identity": identity, "prediction_tolerance": {"rtol": 1e-5, "atol": 1e-6},
               "diagnostic_definition": DIAGNOSTIC_DEFINITION,
               "implementation_sha256": {Path(module.__file__).name: tokens_sha(module.__file__)
                                         for module in (controlled_models, inputs)},
               }
    context["implementation_sha256"][Path(__file__).name] = tokens_sha(__file__)
    output = fit_path.parent / f"seed{config.seed}.diagnostics-v2.json"
    if output.exists():
        saved = read_diagnostics(fit_path)["record"]
        if saved.get("context") != context:
            raise ValueError("Existing diagnostics belong to different evidence")
        return saved
    if not producer:
        raise ValueError("Diagnostic inference requires execution producer evidence")
    loaders = _make_loaders(streams, config)
    validate_loaders(streams, config, loaders)
    run_identity.validate_loaders(identity, loaders)
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    if (payload.get("format") != "fusion-state-dict-v1" or payload.get("identity") != identity
            or payload.get("best_epoch") != result.best_epoch or payload.get("config") != result.config):
        raise ValueError("Best-weight payload differs from the saved fit")
    with torch.random.fork_rng(devices=[]):
        model = build_model(streams, streams.spec.method, config, settings=settings)
    error = None
    try:
        model.load_state_dict(payload["state_dict"], strict=True)
        model.to(device).eval()
        model.collect_norms = True
        summaries, prediction, truth = _diagnostic_rows(model, loaders["test"], streams.cohort, device)
    except BaseException as caught:
        error = caught
        raise
    finally:
        try:
            model.cpu()
        except BaseException as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Diagnostic model cleanup also failed: {cleanup_error}")
        finally:
            del model
    if (not np.array_equal(np.asarray(truth, np.float32), np.asarray(result.test_truth, np.float32))
            or not np.allclose(prediction, result.test_prediction, rtol=1e-5, atol=1e-6)):
        raise ValueError("Best-weight inference does not reproduce saved test order/predictions within tolerance")
    record = {"schema": "region-diagnostics.v2", "context": context, "producer": producer,
              "summary": "per-row mean gates and feature/update L2 norms in each true annotated region",
              "rows": summaries}
    record["sha256"] = inputs._digest(record)
    inputs._publish_once(output, record)
    return record


def _diagnostic_rows(model, loader, cohort, device):
    """Collect the same test-row quantities while keeping inference separate from I/O."""
    row_lookup = {row_id: index for index, row_id in enumerate(cohort.row_ids)}
    summaries, prediction, truth = [], [], []
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device)
            features, valid, aux = model.features(batch)
            prediction.extend(model.head(features, valid).squeeze(-1).cpu().tolist())
            truth.extend(batch.labels.cpu().tolist())
            for batch_index, row_id in enumerate(batch.row_ids):
                layout = cohort.layouts[row_lookup[row_id]]
                spans = batch.positions[batch_index]
                centers = np.array([(left + right - 1) // 2 for left, right in spans])
                regions = {"utr5": centers < layout.cds_start,
                           "cds": (centers >= layout.cds_start) & (centers < layout.cds_end),
                           "utr3": centers >= layout.cds_end}
                row = {"row_id": row_id, "positions": len(spans), "regions": {}}
                for name, select in regions.items():
                    values = {"positions": int(select.sum())}
                    for diagnostic in ("gates", "update_weights", "feature_norms", "contribution_norms",
                                       "anchor_norm", "raw_update_norms", "update_norms", "fused_norm"):
                        if diagnostic in aux:
                            value = aux[diagnostic]
                            if diagnostic == "gates" and value.ndim == 2:
                                # Sequence-level gate, constant on real RNA positions.
                                value = value[:, None, :].expand(-1, features.shape[1], -1)
                            matrix = value[batch_index, :len(spans)].cpu().numpy()
                            values[diagnostic] = matrix[select].mean(axis=0).tolist() if select.any() else None
                    row["regions"][name] = values
                summaries.append(row)
    return summaries, prediction, truth


def comparisons(panel):
    """Prespecified contrasts; pair seeds and rows rather than pool predictions."""
    by = {(spec.rna_encoder, spec.grid, spec.method, spec.mask): spec.key for spec in panel}
    contrasts = []
    for encoder in ("rnafm", "rinalmo"):
        for grid in ("native", "codon_pool"):
            lookup = lambda method, mask="true": by[(encoder, grid, method, mask)]
            for label, first, second in (("B-A", "concat", "rna_only"), ("C-B", "concat_mask", "concat"),
                                         ("D-C", "position_gate", "concat_mask"), ("E-D", "attention_cds", "position_gate"),
                                         ("D-position-sequence", "position_gate", "sequence_gate"),
                                         ("D-position-nongated", "position_gate", "position_control_residual"),
                                         ("E-position-sequence", "attention_cds", "attention_cds_sequence"),
                                         ("E-position-ungated", "attention_cds", "attention_cds_ungated")):
                contrasts.append((f"{encoder}/{grid}/{label}", lookup(first), lookup(second)))
            for method in ("concat_mask", "position_gate", "attention_cds"):
                contrasts.append((f"{encoder}/{grid}/{method}/true-permuted", lookup(method), lookup(method, "permuted")))
        for method, mask in CORE:
            contrasts.append((f"{encoder}/{method}/{mask}/native-pooled",
                              by[(encoder, "native", method, mask)], by[(encoder, "codon_pool", method, mask)]))
    return contrasts


def validation_selected_single(fits, panel, *, panel_scope=None):
    """Select once on seed-0 validation from every declared single, never a subset."""
    candidates = tuple(spec for spec in panel if spec.method in ("rna_only", "protein_only"))
    expected = tuple(spec for spec in fit_panel(panel_scope=panel_scope)
                     if spec.method in ("rna_only", "protein_only"))
    if candidates != expected:
        if panel_scope == "focused":
            raise ValueError("Strongest-single selection requires both RNA-FM grids and native protein")
        raise ValueError("Strongest-single selection requires all four RNA configurations and native protein")
    rows = []
    for spec in candidates:
        results = fits.get(spec.key, [])
        if len(results) != 3 or [r.config.get("seed") for r in results] != [0, 1, 2]:
            raise ValueError("Every single candidate requires seeds 0, 1 and 2 in order")
        score = results[0].val_score
        if type(score) not in (int, float) or not np.isfinite(score):
            raise ValueError("Single selection requires finite seed-0 validation scores")
        rows.append({"fit": spec.key, "validation": score})
    # Stable max preserves the declared panel order for exact ties.
    selected = max(rows, key=lambda row: row["validation"])["fit"]
    return {"selection_seed": 0, "selected": selected, "candidates": rows,
            "tie_break": "declared panel order", "held_fixed_for_training_seeds": [0, 1, 2],
            "attention_anchor": "rna"}


def saved_comparisons(root, *, dataset_key, draws, bootstrap_seed, producer, run_analysis=False,
                      panel_scope=None):
    """Read or explicitly compute the complete report for the selected three-seed panel."""
    if panel_scope is not None and dataset_key != "rnahl-human":
        raise ValueError("The focused and expanded execution panels apply to human half-life")
    panel = fit_panel(panel_scope=panel_scope)
    directory = Path(root) / dataset_key
    preparation = read_preparation(directory / "preparation.json")
    fits, evidence = {}, {}
    reference_budget = reference_settings = reference_implementation = None
    seen_encoders = {}
    for spec in panel:
        fits[spec.key] = []
        for seed in (0, 1, 2):
            path = directory / "fits" / spec.key / f"seed{seed}.json"
            result = read_fit(path, preparation=preparation)
            if result.config["seed"] != seed or result.extra_fields["identity"]["inputs"]["spec"] != asdict(spec):
                raise ValueError("Result name and requested comparison cell differ")
            identity = result.extra_fields["identity"]
            observed_slice = identity["loader"].get("batch_slice_size")
            if panel_scope is None and observed_slice is not None:
                raise ValueError("Read the sliced native attention fit as a separate pilot")
            if panel_scope is not None and (
                    observed_slice != half_life_slice_size(spec) or result.config["batch_size"] != 32):
                raise ValueError(f"Fit {spec.key} seed {seed} differs from the matched half-life batching policy")
            budget = {key: value for key, value in result.config.items() if key != "seed"}
            settings = identity["model"]["settings"]
            implementation = identity["model"].get("implementation_sha256")
            if not isinstance(implementation, dict) or not implementation:
                raise ValueError("Comparison cells require recorded implementation hashes")
            if reference_budget is None:
                reference_budget, reference_settings = budget, settings
                reference_implementation = implementation
            if budget != reference_budget or settings != reference_settings:
                raise ValueError("Comparison cells have different optimizer or architecture settings")
            if implementation != reference_implementation:
                raise ValueError("Comparison cells were produced by different implementation revisions")
            for key, cache in identity["inputs"]["encoders"].items():
                if key in seen_encoders and seen_encoders[key] != cache:
                    raise ValueError("Comparison cells use different cached representations for the same encoder")
                seen_encoders[key] = cache
            fits[spec.key].append(result)
            evidence[str(path.relative_to(directory))] = tokens_sha(path)
    selection = validation_selected_single(fits, panel, panel_scope=panel_scope)
    requested = comparisons(fit_panel()) if panel_scope == "focused" else comparisons(panel)
    if panel_scope is not None:
        requested = [(label, first, second) for label, first, second in requested
                     if first in fits and second in fits]
        for encoder in ("rnafm", "rinalmo") if panel_scope == "expanded" else ("rnafm",):
            for grid in ("native", "codon_pool"):
                first = FitSpec(encoder, grid, "attention_cds", "true").key
                second = FitSpec(encoder, grid, "rna_only", "true").key
                requested.append((f"{encoder}/{grid}/E-A", first, second))
    requested += [(f"{spec.rna_encoder}/{spec.grid}/{spec.method}/{spec.mask}/best-single",
                   spec.key, selection["selected"]) for spec in panel
                  if spec.method not in ("rna_only", "protein_only")]
    # Keep older complete-map report descriptions intact when reading that evidence.
    resampling = ("recorded homology groups and unmapped-gene groups"
                  if preparation["cohort"]["unmapped_gene_policy"] == "gene" else "homology groups")
    context = {"preparation_sha256": preparation["sha256"], "sources": evidence,
               "implementation_sha256": reference_implementation,
               "seeds": [0, 1, 2], "draws": draws, "bootstrap_seed": bootstrap_seed,
               "contrasts": [list(c) for c in requested], "metric": "Spearman",
               "single_selection": selection,
               "resampling": f"{resampling}; average per-seed scores in each paired draw"}
    schema = "region-three-seed-report.v2"
    report_file = "three_seed_controls_v2.json"
    if panel_scope is not None:
        schema = "region-three-seed-half-life.v1"
        report_file = f"three_seed_half_life_{panel_scope}_v1.json"
        context["panel"] = panel_scope
        context["batch_slice_sizes"] = {spec.key: half_life_slice_size(spec) for spec in panel}
    path = directory / "reports" / report_file
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("schema") != schema or saved.get("context") != context:
            raise ValueError("Existing report differs; preserve it and select a separate study destination")
        return saved
    if not run_analysis:
        return None
    if type(draws) is not int or draws < 1 or type(bootstrap_seed) is not int or not producer:
        raise ValueError("Explicit positive draw count, seed and producer evidence are required")
    first = next(iter(fits.values()))[0]
    truth = np.asarray(first.test_truth)
    # Check score/prediction agreement only when calculating a new report.
    for fit_key, results in fits.items():
        for result in results:
            if not np.array_equal(np.asarray(result.test_truth), truth):
                raise ValueError("Comparison fits have different ordered test targets")
            measured = train.score_rows("regression", truth, np.asarray(result.test_prediction))
            if not np.isfinite(measured) or not np.isclose(measured, result.test_score, rtol=1e-7, atol=1e-8):
                raise ValueError(
                    f"{fit_key} seed {result.config['seed']}: "
                    "saved score differs from its predictions or is undefined."
                )
    groups = np.asarray(preparation["cohort"]["groups"])[preparation["positions"]["test"]]
    predictions = {key: [np.asarray(result.test_prediction) for result in results] for key, results in fits.items()}
    intervals = train.seed_averaged_bootstrap("regression", truth, predictions, requested,
                                             groups=groups, draws=draws, seed=bootstrap_seed)
    # Undefined group draws are not silently dropped or converted to evidence.
    if any(not np.isfinite(row[key]) for row in intervals for key in ("difference", "ci_low", "ci_high")):
        raise ValueError("Bootstrap contains undefined statistics; no report was published")
    summary = []
    for spec in panel:
        values = [result.test_score for result in fits[spec.key]]
        summary.append({**asdict(spec), "seed_scores": values, "mean": float(np.mean(values)),
                        "seed_sd": float(np.std(values, ddof=1)),
                        "parameters": fits[spec.key][0].extra_fields["identity"]["model"]["parameter_counts"]})
    record = {"schema": schema, "context": context, "producer": producer,
              "summary": summary, "contrasts": intervals}
    inputs._publish_once(path, record)
    return record
