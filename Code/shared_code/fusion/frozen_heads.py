"""Stage A: train a prediction head on a frozen fusion, the way Mina's plan asks.

Her prediction-head plan runs the comparison in two stages, and the project has only ever run
the second one:

    Stage A: cache representations from training-only checkpoints; freeze encoders and
    fusion. Train each head on identical grouped training splits ...
    Stage B: jointly retrain fusion and the best head, and compare against jointly trained
    TextCNN. This checks whether the frozen fusion checkpoint was biased toward its original
    head.

Every fit in the prediction-head recipe is Stage B: the fusion and the head move together, so
a head that scores higher may have pulled the fusion with it. Stage A holds the fusion still,
which is the comparison the plan puts first, because it asks what a head can read out of one
fixed representation rather than what a fusion and a head can become together. The plan's own
wording for why both are needed is in the Stage B sentence: a fusion trained with a TextCNN
may suit a TextCNN, and only the pair of stages can tell that apart from a better head.

**What is frozen, and where the seam is.** A fused model here is a codon grid, a fusion head,
and a prediction head, and its forward pass is `self.head(self.fusion(grid, mask), mask)`. The
representation the plan calls Z is the first argument of that call: one vector per position
before any pooling, which is the only thing a prediction head ever sees. ``representation``
returns it, for a fused model or for a single-encoder model, by running everything up to that
seam with the parameters in evaluation mode and gradients off.

**Z is held in memory for the run, not written to disk.** The plan says to cache it, and the
reason is that recomputing it for every head wastes a forward pass of the frozen encoders.
Within one run that is satisfied by computing it once and reading it eight times, which is
what ``represent_splits`` does. A disk format would be a third cache convention in this
repository, and a versioned artifact whose only consumer is this function; the identity of the
checkpoint Z came from is recorded in every result instead, which is what a later reader needs.

**A result of Stage A is written in the shape Stage B writes.** The fusion-gain report reads
``predictions[head][arm][seed]``, and nothing in it depends on which stage produced a fit, so
one report serves both and the two can be set side by side. Each record carries ``stage``,
the checkpoint's hash and the frozen variant, so a Stage A fit can never be read as a Stage B
fit by accident.

**What it cannot do without the weights.** Stage A needs a trained fusion, which means the
checkpoint a Newton fit wrote beside its result JSON. ``.gitignore`` excludes ``*.checkpoint``,
so those files have to be kept and returned deliberately; without them this module has nothing
to freeze, and the plan's Stage A means refitting from scratch.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from . import blf
from .prediction_heads import make_head
from .train import TrainConfig, loss_function, score_rows

SCHEMA = "frozen-head-fit.v1"
STAGE = "A"


def representation(model, batch):
    """Z and its mask: what the prediction head sees, with the fusion held still.

    Works for a fused model and for a single-encoder model, which is what the plan's Δ needs:
    the same head has to be read out of the fused representation and out of one stream.
    """
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            if isinstance(model, blf.BioLangFusion):
                grid, mask = model.grid(batch.streams["dna"], batch.streams["rna"],
                                        batch.streams["prot"], batch.codons,
                                        batch.tokens["dna"])
                fused, _ = model.fusion(grid, mask)
                return fused, mask
            if isinstance(model, blf.GriddedUnimodal):
                # The same placement its forward does, stopping before the head.
                target = int(batch.codons.max())
                mask = blf.mask_of(batch.codons, target)
                stream = model.grid.place(model.modality, batch.streams[model.modality],
                                          target, batch.tokens[model.modality])
                return stream * mask.unsqueeze(-1), mask
            if isinstance(model, blf.Unimodal):
                stream = batch.streams[model.modality]
                return stream, blf.mask_of(batch.tokens[model.modality], stream.shape[1])
    finally:
        model.train(was_training)
    raise TypeError(f"{type(model).__name__} has no fusion seam this module knows")


def represent_splits(model, loaders, device="cpu"):
    """Z, its mask and the labels for every split, computed once for every head to read."""
    held = {}
    for split, loader in loaders.items():
        rows, masks, labels = [], [], []
        for batch in loader:
            on_device = batch.to(device)
            z, mask = representation(model, on_device)
            rows.append(z.detach().cpu())
            masks.append(mask.detach().cpu())
            labels.append(on_device.labels.detach().cpu())
            del on_device
        held[split] = _concatenate(rows, masks, labels)
    return held


def _concatenate(rows, masks, labels):
    """One padded block per split; batches can differ in width, so pad to the widest."""
    width = max(part.shape[1] for part in rows)
    depth = rows[0].shape[-1]
    z = torch.zeros(sum(part.shape[0] for part in rows), width, depth)
    mask = torch.zeros(z.shape[0], width, dtype=torch.bool)
    at = 0
    for part, part_mask in zip(rows, masks):
        z[at:at + part.shape[0], :part.shape[1]] = part
        mask[at:at + part.shape[0], :part_mask.shape[1]] = part_mask
        at += part.shape[0]
    return {"z": z, "mask": mask, "labels": torch.cat(labels)}


def checkpoint_identity(path):
    """What a Stage A fit records about the fusion it froze."""
    path = Path(path)
    return {"checkpoint": path.name,
            "checkpoint_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def load_frozen(path, builder, *, device="cpu"):
    """Rebuild a model and load one saved state into it, with every parameter frozen.

    ``builder`` makes the architecture the checkpoint belongs to, which the caller takes from
    the fit's recorded identity rather than guessing: a state loaded into a different shape
    raises here rather than training something that is not the model that was fitted.
    """
    model = builder()
    state = torch.load(Path(path), map_location=device, weights_only=True)
    state = state.get("model", state) if isinstance(state, dict) else state
    model.load_state_dict(state)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def fit_frozen_head(head_name, held, *, task, config=None, channels=None, n_outputs=1,
                    device="cpu", log=None):
    """Train one head on a frozen Z, watching the validation score, as ``train.run`` does.

    The optimizer, the early stop and the restored best weights follow the shared loop: the
    weights with the best validation score are restored before the test split is read, so a
    Stage A score belongs to a head chosen without it.
    """
    config = config or TrainConfig()
    channels = config.channels if channels is None else channels
    # The shared loop seeds all three generators from the config before it builds a model;
    # the head's initialization and the batch order then follow the seed the fit records.
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    width = held["train"]["z"].shape[-1]
    head = make_head(head_name, width, n_outputs, channels=channels).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.lr,
                                  weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", patience=config.plateau_patience)
    criterion = loss_function(task)
    generator = torch.Generator().manual_seed(config.seed)

    def predict(split):
        head.eval()
        with torch.no_grad():
            z, mask = held[split]["z"].to(device), held[split]["mask"].to(device)
            output = head(z, mask)
        return output.squeeze(-1) if task == "regression" else output

    def score(split):
        output = predict(split)
        truth = held[split]["labels"].cpu().numpy()
        guess = (output.cpu().numpy() if task == "regression"
                 else output.argmax(dim=-1).cpu().numpy())
        return score_rows(task, truth, guess), guess

    rows = held["train"]["z"].shape[0]
    best = {"score": None, "state": None, "epoch": 0}
    waited = 0
    for epoch in range(1, config.max_epochs + 1):
        head.train()
        order = torch.randperm(rows, generator=generator)
        for start in range(0, rows, config.batch_size):
            picked = order[start:start + config.batch_size]
            z = held["train"]["z"][picked].to(device)
            mask = held["train"]["mask"][picked].to(device)
            labels = held["train"]["labels"][picked].to(device)
            output = head(z, mask)
            output = output.squeeze(-1) if task == "regression" else output
            loss = criterion(output, labels.float() if task == "regression" else labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        validation, _ = score("val")
        # An undefined score counts as no improvement, and the first epoch is always kept,
        # which is the shared loop's rule for a Spearman that is not yet defined.
        improved = best["score"] is None or (np.isfinite(validation)
                                             and validation > best["score"])
        if improved:
            best = {"score": float(validation) if np.isfinite(validation) else None,
                    "state": {k: v.detach().clone() for k, v in head.state_dict().items()},
                    "epoch": epoch}
            waited = 0
        else:
            waited += 1
        schedule.step(validation if np.isfinite(validation) else -np.inf)
        if log is not None:
            log(f"  {head_name} epoch {epoch}: validation {validation:.4f}")
        if waited >= config.early_stopping_patience:
            break
    head.load_state_dict(best["state"])
    test_score, test_prediction = score("test")
    validation_score, _ = score("val")
    return {"schema": SCHEMA, "stage": STAGE, "head": head_name, "task": task,
            "config": asdict(config), "channels": channels,
            "epochs": epoch, "best_epoch": best["epoch"],
            "val_score": float(validation_score), "test_score": float(test_score),
            "test_prediction": [float(value) for value in np.asarray(test_prediction).ravel()],
            "test_truth": [float(value) for value in
                           held["test"]["labels"].cpu().numpy().ravel()],
            "parameters": sum(p.numel() for p in head.parameters())}


def run_stage_a(heads, held, *, task, frozen, config=None, channels=None, n_outputs=1,
                device="cpu", results_dir=None, tag=None, log=print):
    """Every head on one frozen representation, written in the shape Stage B writes.

    ``frozen`` is what the representation came from: the recorded variant, the benchmark and
    the checkpoint identity. It is copied into every result, so a Stage A fit carries the
    fusion it froze and can never be read as a jointly trained one.
    """
    written = {}
    for head_name in heads:
        if log is not None:
            log(f"{frozen.get('variant', '?')} / frozen / {head_name}")
        record = fit_frozen_head(head_name, held, task=task, config=config, channels=channels,
                                 n_outputs=n_outputs, device=device)
        record["frozen"] = dict(frozen)
        record["variant"] = f"{frozen.get('variant', 'frozen')}@{head_name}"
        record["benchmark"] = frozen.get("benchmark")
        if results_dir is not None:
            name = tag(head_name) if callable(tag) else f"{tag or 'stage-a'}__{head_name}"
            path = Path(results_dir) / f"{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                raise FileExistsError(f"{path} exists; completed evidence is never replaced")
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            written[head_name] = path
        else:
            written[head_name] = record
    return written


def stage_predictions(records):
    """Stage A records arranged the way the fusion-gain report reads them."""
    predictions, validation = {}, {}
    for record in records:
        head, arm = record["head"], record["frozen"]["variant"]
        seed = record["config"]["seed"]
        predictions.setdefault(head, {}).setdefault(arm, {})[seed] = np.asarray(
            record["test_prediction"], dtype=float)
        validation.setdefault(head, {}).setdefault(arm, {})[seed] = record["val_score"]
    return predictions, validation
