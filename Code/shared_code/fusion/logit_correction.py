"""Anchor correction for a classification benchmark: the logit form of Step 2.

Step 2 of the Biological Fusion Plan asks whether the other encoders can correct the strongest
single encoder. For a regression target the corrector learns the anchor's error and the
prediction is the anchor plus that correction; ``correction_experiment`` implements it. E. coli
protein production has three classes, so there is no single error to subtract, and the plan
gives the form to use instead:

    logits = anchor logits + correction logits

where the corrector reads only the auxiliary encoders, the anchor's logits are fixed, and the
sum is trained with cross-entropy on the class labels.

**The anchor's training-row logits are out of fold.** A corrector trained on logits the anchor
produced for rows it was fitted on would learn from an anchor that already knows the answer.
The training rows are split into group-aware folds, identical sequences staying together. For
each fold an anchor is fitted on the other folds, with stopping rows taken from those folds,
and predicts the held-out fold. Validation and test rows get the final anchor's logits, the
anchor fitted on all training rows and stopped on the validation split. The final test split
is never used for fitting or selection.

**Two controls.** A corrector has parameters of its own, so a gain has to beat the same
corrector given inputs that cannot carry the answer: the auxiliary inputs of another row of
the same split (``shuffle``), and Gaussian features with each feature's training mean and
spread (``random``).

**This module is separate from the regression study on purpose.** Every saved regression fit
records a hash of ``correction_experiment.py``, so adding classification there would make the
notebook refuse the evidence already reported. Nothing here imports it. This module trains its
own anchors from the token caches and reads no earlier fit.

The optimizer settings are the trainer's, read from ``train.TrainConfig``: Adam, the learning
rate reduced on a validation plateau, the best epoch chosen on validation accuracy, and early
stopping.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from . import blf
from .codon_grid import CodonGrid, mask_of
from .textcnn import TextCNN

SCHEMA = "logit-correction.fit.v1"
MODALITIES = ("dna", "rna", "prot")
CONTROLS = ("real", "shuffle", "random")
N_FOLDS = 5
STOP_FRACTION = 0.1
RANDOM_STATISTICS_ROWS = 256


def sequence_groups(streams):
    """One id per distinct sequence, so identical sequences stay on one side of every split."""
    return np.unique(streams.rows["sequence"].to_numpy(), return_inverse=True)[1]


def fold_of_rows(groups, positions, n_folds=N_FOLDS, seed=0):
    """The fold of each row in ``positions``; whole groups share a fold."""
    positions = np.asarray(positions)
    members = np.unique(groups[positions])
    if len(members) < n_folds:
        raise ValueError(f"{len(members)} sequence groups cannot fill {n_folds} folds.")
    order = np.random.default_rng(seed).permutation(len(members))
    fold_of_group = dict(zip(members[order].tolist(), (np.arange(len(members)) % n_folds).tolist()))
    return np.array([fold_of_group[int(g)] for g in groups[positions]])


def stopping_split(groups, positions, fraction=STOP_FRACTION, seed=0):
    """(fit, stop) rows of ``positions``, with whole groups on one side."""
    positions = np.asarray(positions)
    members = np.unique(groups[positions])
    n_stop = max(1, int(round(fraction * len(members))))
    if n_stop >= len(members):
        raise ValueError("Too few sequence groups to set stopping rows aside.")
    chosen = set(np.random.default_rng(seed).permutation(members)[:n_stop].tolist())
    is_stop = np.array([int(g) in chosen for g in groups[positions]])
    return positions[~is_stop], positions[is_stop]


def _row_seed(*parts):
    return int(hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16], 16)


def shuffled_donors(positions, seed):
    """Each row's donor of auxiliary inputs: another row of the same split where possible."""
    positions = np.asarray(positions)
    if len(positions) < 2:
        raise ValueError("A shuffle control needs at least two rows.")
    shift = int(np.random.default_rng(seed).integers(1, len(positions)))
    order = np.random.default_rng(seed + 1).permutation(len(positions))
    donors = np.empty(len(positions), dtype=np.int64)
    donors[order] = positions[np.roll(order, shift)]
    return dict(zip(positions.tolist(), donors.tolist()))


def training_statistics(streams, train_positions, modalities, seed=0):
    """Each auxiliary feature's mean and spread over the tokens of sampled training rows."""
    rows = np.random.default_rng(seed).permutation(np.asarray(train_positions))[:RANDOM_STATISTICS_ROWS]
    statistics = {}
    for modality in modalities:
        tokens = np.concatenate([np.asarray(streams.caches[modality][int(r)], dtype=np.float32)
                                 for r in rows])
        statistics[modality] = (tokens.mean(axis=0), tokens.std(axis=0) + 1e-6)
    return statistics


@dataclass
class OffsetBatch(blf.GridBatch):
    offsets: object

    def to(self, device):
        base = super().to(device)
        return OffsetBatch(base.streams, base.tokens, base.codons, base.labels,
                           self.offsets.to(device))


def _collate(rows):
    base = blf.collate([row[:3] for row in rows])
    return OffsetBatch(base.streams, base.tokens, base.codons, base.labels,
                       torch.as_tensor(np.stack([row[3] for row in rows]), dtype=torch.float32))


class RowDataset(Dataset):
    """Chosen rows with their labels and fixed anchor logits; a control replaces the inputs."""

    def __init__(self, streams, positions, modalities, offsets, control=None):
        self.streams, self.positions = streams, np.asarray(positions)
        self.modalities, self.offsets = tuple(modalities), offsets
        self.control = control or {"kind": "real"}
        if self.control["kind"] not in CONTROLS:
            raise ValueError(f"control must be one of {CONTROLS}")
        self.lengths = streams.rows["length"].to_numpy()

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        receiver = int(self.positions[index])
        kind = self.control["kind"]
        donor = self.control["donors"][receiver] if kind == "shuffle" else receiver
        features = {}
        for modality in self.modalities:
            values = np.array(self.streams.caches[modality][donor], dtype=np.float32)
            if kind == "random":
                mean, spread = self.control["statistics"][modality]
                rng = np.random.default_rng(_row_seed(self.control["seed"], receiver, modality))
                values = (rng.standard_normal(values.shape) * spread + mean).astype(np.float32)
            features[modality] = torch.from_numpy(values)
        return (features, int(self.lengths[donor]) // 3,
                np.int64(self.streams.labels[receiver]), self.offsets[receiver])


def make_loader(dataset, batch_size, shuffle, seed):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                      collate_fn=_collate, num_workers=0)


class Anchor(nn.Module):
    """One stream at its own resolution under a TextCNN: the trainer's single-encoder model."""

    def __init__(self, widths, modality, n_outputs, channels):
        super().__init__()
        self.modality = modality
        self.head = TextCNN(widths[modality], n_outputs, channels=channels)

    def forward(self, batch):
        stream = batch.streams[self.modality]
        return self.head(stream, mask_of(batch.tokens[self.modality], stream.shape[1]))


class Corrector(nn.Module):
    """The auxiliary streams on the codon grid under a TextCNN, added to fixed anchor logits."""

    def __init__(self, widths, resolutions, modalities, n_outputs, channels, tconv):
        super().__init__()
        self.modalities = tuple(modalities)
        self.grid = CodonGrid(widths["dna"], tconv=tconv, resolutions=resolutions)
        self.head = TextCNN(sum(widths[m] for m in self.modalities), n_outputs, channels=channels)

    def correction(self, batch):
        length = int(batch.codons.max())
        mask = mask_of(batch.codons, length)
        features = torch.cat([self.grid.place(m, batch.streams[m], length, batch.tokens[m])
                              for m in self.modalities], dim=-1) * mask.unsqueeze(-1)
        return self.head(features, mask)

    def forward(self, batch):
        return batch.offsets + self.correction(batch)


def predict_logits(model, loader, device):
    """(labels, logits) over a loader, in its order."""
    model.eval()
    labels, logits = [], []
    with torch.no_grad():
        for batch in loader:
            moved = batch.to(device)
            logits.append(model(moved).cpu().numpy())
            labels.append(moved.labels.cpu().numpy())
    return np.concatenate(labels), np.concatenate(logits)


def accuracy(labels, logits):
    return float((np.asarray(labels) == np.asarray(logits).argmax(axis=1)).mean())


def train_model(model, train_loader, stop_loader, config, device):
    """Fit to the early stop on validation accuracy and restore the best epoch."""
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimiser = torch.optim.Adam(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimiser, mode="max", patience=config.plateau_patience)
    best = {"score": -float("inf"), "epoch": -1, "state": None}
    history = []
    for epoch in range(config.max_epochs):
        model.train()
        running = 0.0
        for batch in train_loader:
            moved = batch.to(device)
            optimiser.zero_grad()
            loss = criterion(model(moved), moved.labels)
            loss.backward()
            optimiser.step()
            running += float(loss.detach()) * len(moved.labels)
        labels, logits = predict_logits(model, stop_loader, device)
        score = accuracy(labels, logits)
        schedule.step(score)
        history.append({"epoch": epoch, "train_loss": running / len(train_loader.dataset),
                        "val_accuracy": score})
        if score > best["score"] or best["state"] is None:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= config.early_stopping_patience:
            break
    model.load_state_dict(best["state"])
    return {"best_epoch": best["epoch"], "epochs": len(history), "val_accuracy": best["score"],
            "history": history}


def _publish(path, record):
    path = Path(path)
    pending = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".partial",
                                 delete=False)
    try:
        with pending:
            json.dump(record, pending)
        os.replace(pending.name, path)
    finally:
        Path(pending.name).unlink(missing_ok=True)


def _saved(path, identity):
    """A completed fit with this identity, or None; a different one is refused, not replaced."""
    path = Path(path)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("schema") != SCHEMA or record.get("identity") != identity:
        raise ValueError(f"{path.name} was fitted under a different identity; preserve it.")
    return record


def _zeros(streams):
    return np.zeros((len(streams.rows), streams.n_outputs), dtype=np.float32)


def fit_anchor(streams, modality, *, fit_rows, stop_rows, predict_rows, config, device, path,
               identity, producer=None):
    """Fit one anchor and save its logits on each named set of rows; reuse a completed fit."""
    record = _saved(path, identity)
    if record is None:
        torch.manual_seed(config.seed)
        model = Anchor(streams.widths, modality, streams.n_outputs, config.channels)
        zeros = _zeros(streams)

        def loader(rows, shuffle):
            return make_loader(RowDataset(streams, rows, (modality,), zeros), config.batch_size,
                               shuffle, config.seed)

        fitted = train_model(model, loader(fit_rows, True), loader(stop_rows, False), config, device)
        predictions = {}
        for name, rows in predict_rows.items():
            labels, logits = predict_logits(model, loader(rows, False), device)
            predictions[name] = {"positions": np.asarray(rows).tolist(), "truth": labels.tolist(),
                                 "logits": logits.tolist(), "accuracy": accuracy(labels, logits)}
        model.to("cpu")
        record = {"schema": SCHEMA, "identity": identity, "fit": fitted,
                  "predictions": predictions, "producer": producer}
        _publish(path, record)
    return record


def anchor_offsets(streams, anchor, *, splits, groups, config, device, output, identity_of,
                   producer=None, log=print):
    """Fixed anchor logits for every row: out of fold on training rows, final elsewhere."""
    train = np.asarray(splits["train"])
    final = fit_anchor(
        streams, anchor, fit_rows=train, stop_rows=splits["val"],
        predict_rows={"val": splits["val"], "test": splits["test"]}, config=config,
        device=device, path=output / f"anchor__final__seed{config.seed}.json",
        identity=identity_of("anchor", "final"), producer=producer)
    if log:
        log(f"  final anchor: test accuracy {final['predictions']['test']['accuracy']:.4f}")
    offsets = np.full((len(streams.rows), streams.n_outputs), np.nan, dtype=np.float32)
    for name in ("val", "test"):
        offsets[np.asarray(splits[name])] = np.asarray(final["predictions"][name]["logits"])
    folds = fold_of_rows(groups, train, seed=config.seed)
    for fold in range(N_FOLDS):
        held, rest = train[folds == fold], train[folds != fold]
        fit_rows, stop_rows = stopping_split(groups, rest, seed=config.seed + fold)
        if set(groups[held].tolist()) & set(groups[rest].tolist()):
            raise ValueError("A sequence group crosses an out-of-fold boundary.")
        record = fit_anchor(
            streams, anchor, fit_rows=fit_rows, stop_rows=stop_rows, predict_rows={"held": held},
            config=config, device=device,
            path=output / f"anchor__fold{fold}__seed{config.seed}.json",
            identity=identity_of("anchor", f"fold{fold}"), producer=producer)
        offsets[held] = np.asarray(record["predictions"]["held"]["logits"])
    used = np.concatenate([train, splits["val"], splits["test"]])
    if not np.isfinite(offsets[used]).all():
        raise ValueError("Every training, validation and test row needs anchor logits.")
    out_of_fold = accuracy(streams.labels[train], offsets[train])
    if log:
        log(f"  out-of-fold anchor: training accuracy {out_of_fold:.4f}")
    return offsets, final, out_of_fold


def fit_corrector(streams, modalities, control, offsets, *, splits, config, device, path,
                  identity, producer=None):
    """Fit one corrector on the auxiliary ``modalities`` and save its corrected test logits."""
    record = _saved(path, identity)
    if record is None:
        torch.manual_seed(config.seed)
        model = Corrector(streams.widths, streams.resolutions, modalities, streams.n_outputs,
                          config.channels, config.tconv)
        if control == "shuffle":
            donors = {}
            for index, name in enumerate(("train", "val", "test")):
                donors.update(shuffled_donors(splits[name], config.seed * 10 + index))
            spec = {"kind": "shuffle", "donors": donors}
        elif control == "random":
            spec = {"kind": "random", "seed": config.seed,
                    "statistics": training_statistics(streams, splits["train"], modalities,
                                                      config.seed)}
        else:
            spec = {"kind": "real"}

        def loader(name, shuffle):
            return make_loader(RowDataset(streams, splits[name], modalities, offsets, spec),
                               config.batch_size, shuffle, config.seed)

        fitted = train_model(model, loader("train", True), loader("val", False), config, device)
        labels, logits = predict_logits(model, loader("test", False), device)
        model.to("cpu")
        anchor_logits = offsets[np.asarray(splits["test"])]
        record = {
            "schema": SCHEMA, "identity": identity, "fit": fitted, "producer": producer,
            "test": {"positions": np.asarray(splits["test"]).tolist(), "truth": labels.tolist(),
                     "logits": logits.tolist(), "anchor_logits": anchor_logits.tolist(),
                     "accuracy": accuracy(labels, logits),
                     "anchor_accuracy": accuracy(labels, anchor_logits)},
        }
        _publish(path, record)
    return record


def auxiliary_sets(anchor):
    """Each other stream alone, then both together."""
    others = tuple(m for m in MODALITIES if m != anchor)
    return (*((m,) for m in others), others)


def run_case(streams, anchor, config, device, output, *, context, producer=None, log=print):
    """One encoder set at one seed: the anchor, its out-of-fold logits and every corrector."""
    if streams.task != "classification":
        raise ValueError("The logit correction is for a classification benchmark.")
    if anchor not in MODALITIES:
        raise ValueError(f"anchor must be one of {MODALITIES}")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    splits = {name: streams.split_rows(name) for name in ("train", "val", "test")}
    groups = sequence_groups(streams)
    base = {"schema": SCHEMA, "benchmark": streams.key, "encoders": dict(streams.encoders),
            "anchor": anchor, "config": asdict(config), "folds": N_FOLDS,
            "stop_fraction": STOP_FRACTION, "context": context,
            "rows": {name: hashlib.sha256(np.asarray(rows, dtype=np.int64).tobytes()).hexdigest()
                     for name, rows in splits.items()}}

    def identity_of(role, part):
        return {**base, "role": role, "part": part}

    offsets, final, out_of_fold = anchor_offsets(
        streams, anchor, splits=splits, groups=groups, config=config, device=device,
        output=output, identity_of=identity_of, producer=producer, log=log)
    results = {}
    for modalities in auxiliary_sets(anchor):
        for control in CONTROLS:
            name = "+".join(modalities)
            record = fit_corrector(
                streams, modalities, control, offsets, splits=splits, config=config,
                device=device,
                path=output / f"correction__{name}__{control}__seed{config.seed}.json",
                identity=identity_of("correction", f"{name}:{control}"), producer=producer)
            results[(name, control)] = record["test"]["accuracy"]
            if log:
                log(f"  {name} / {control}: corrected test accuracy "
                    f"{record['test']['accuracy']:.4f}")
    return {"anchor_test_accuracy": final["predictions"]["test"]["accuracy"],
            "out_of_fold_accuracy": out_of_fold, "corrected": results}


def paired_gain(truth, first, second, groups=None, draws=2000, seed=0):
    """Accuracy of ``first`` minus ``second`` with a paired interval, seeds averaged per draw.

    ``first`` and ``second`` are lists of per-seed logits on the same test rows.
    """
    truth = np.asarray(truth)
    hits = [np.mean([np.asarray(l).argmax(axis=1) == truth for l in logits], axis=0)
            for logits in (first, second)]
    difference = hits[0] - hits[1]
    rows = np.arange(len(truth))
    if groups is None:
        members = [rows[i:i + 1] for i in rows]
    else:
        _, inverse = np.unique(np.asarray(groups), return_inverse=True)
        members = [rows[inverse == g] for g in range(inverse.max() + 1)]
    rng = np.random.default_rng(seed)
    drawn = np.empty(draws)
    for index in range(draws):
        pick = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        drawn[index] = difference[pick].mean()
    low, high = np.percentile(drawn, [2.5, 97.5])
    return {"first": float(hits[0].mean()), "second": float(hits[1].mean()),
            "difference": float(difference.mean()), "ci_low": float(low), "ci_high": float(high),
            "groups": len(members)}
