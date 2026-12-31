"""Paired validation comparisons and strict restoration of a saved residual gate."""
from dataclasses import asdict
from pathlib import Path
import hashlib

import numpy as np
import torch

from .. import blf, run_identity, train
from .panel import BENCHMARKS, DESIGNS, PANEL, MODELS, CENTERED, result_folder

SEEDS = (0, 1, 2)
CONTRASTS = (
    (CENTERED, "context_mgelu"), (CENTERED, "masked_concat"),
    ("gelu", "masked_concat"), ("mgelu", "gelu"), ("context_mgelu", "mgelu"),
    ("spline", "gelu"), ("spline", "centered_mgelu"), ("gelu", "sigmoid"),
    ("centered_mgelu", "bounded_mgelu"), ("bounded_context_mgelu", "bounded_mgelu"),
    ("mgelu", "bounded_mgelu"), ("context_mgelu", "bounded_context_mgelu"),
    ("pdf_mgelu", "bounded_mgelu"), ("pdf_mgelu", "mgelu"),
) + tuple((v, "masked_concat") for v in PANEL if v not in ("masked_concat", "gelu"))


def config(seed):
    if seed not in SEEDS:
        raise ValueError("Expected training seed 0, 1 or 2")
    return train.TrainConfig(seed=seed, channels=100, tconv="equation")


def tag(key, variant, seed):
    if key not in BENCHMARKS:
        raise ValueError(key)
    c = config(seed)
    return f"{key}__{DESIGNS[variant]}__lambda{c.entropy_lambda}__ch{c.channels}__{c.tconv}__seed{seed}"


def observations(result, split):
    if split == "val":
        v = result.extra_fields["validation"]
        return np.asarray(v["truth"]), np.asarray(v["prediction"]), result.val_score
    if split == "test":
        return np.asarray(result.test_truth), np.asarray(result.test_prediction), result.test_score
    raise ValueError("Use val or test")


def read_panel(folder, key, split="val"):
    """Missing files stay pending. Reject changed cohorts, scores, seeds or recipes."""
    panel, reference = {}, None
    for variant in MODELS:
        for seed in SEEDS:
            path = result_folder(Path(folder), variant) / (tag(key, variant, seed) + ".json")
            if not path.is_file():
                continue
            result = train.Result.load(path)
            if (result.config != asdict(config(seed)) or result.variant != DESIGNS[variant]
                    or result.benchmark != key):
                raise ValueError(f"Unexpected fit in {path}")
            identity = run_identity.validate_identity(result.extra_fields["identity"],
                config=result.config, variant=result.variant, benchmark=key)
            run_identity.validate_model_request(identity)
            inputs = identity["inputs"]
            if reference is None:
                reference = inputs
            if inputs != reference or inputs["encoders"] != blf.ENCODER_OF_MODALITY:
                raise ValueError(f"Inputs differ in {path}")
            task = inputs["targets"]["task"]
            y, p, score = observations(result, split)
            dtype = np.int64 if task == "classification" else np.float32
            if (run_identity.array_record(y, dtype) != inputs["split_targets"][split]
                    or y.shape != p.shape or not np.isfinite(p).all()
                    or score is None or not np.isclose(train.score_rows(task, y, p), score)):
                raise ValueError(f"Invalid {split} labels, predictions or score in {path}")
            panel.setdefault(variant, {})[seed] = result
    return panel


def sequence_groups(rows, split, inputs):
    """Bind the published split and its earlier exposure to the fit's ordered inputs."""
    if split not in ("val", "test"):
        raise ValueError("Expected val or test")
    if run_identity._rows_record(rows, ("sequence", "length")) != inputs["rows"]:
        raise ValueError("Sequence order differs from saved inputs")
    indices = {s: np.flatnonzero(rows["Split"].to_numpy() == s) for s in ("train", "val", "test")}
    if any(run_identity.array_record(idx, np.int64) != inputs["splits"][s]
           for s, idx in indices.items()):
        raise ValueError("Published split differs from saved inputs")
    # DNA and RNA spellings of the same coding sequence form one cluster.
    seq = rows["sequence"].str.replace("U", "T", regex=False).to_numpy()
    groups = seq[indices[split]]
    seen_train = np.isin(groups, seq[indices["train"]])
    seen = seen_train.copy()
    if split == "test":
        seen |= np.isin(groups, seq[indices["val"]])
    audit = dict(rows=len(groups), sequences=len(set(groups)),
                 shared_with_train=len(set(groups[seen_train])),
                 unseen_rows=int((~seen).sum()), unseen_sequences=len(set(groups[~seen])))
    return groups, np.flatnonzero(~seen), audit


def decision(delta, low, high, minimum):
    """Interpret raw differences before display rounding. None denotes a mechanism check."""
    if any(v is None or not np.isfinite(v) for v in (delta, low, high)):
        return "Interval unavailable"
    if high < 0:
        return "Worse than reference"
    if minimum is None:
        return "Positive difference" if low > 0 else "Direction uncertain"
    if low >= minimum:
        return "Advance · interval meets minimum"
    if delta >= minimum:
        return "Advance · positive interval" if low > 0 else "Useful estimate · uncertain"
    if high < minimum:
        return "Useful gain excluded"
    return "Below minimum · positive" if low > 0 else "Below minimum · uncertain"


def error_counts(truth, candidate, reference):
    """Count paired classification outcomes, including changes between two wrong classes."""
    a, b = candidate == truth, reference == truth
    return dict(both_correct=int((a & b).sum()), fixed=int((a & ~b).sum()),
                introduced=int((~a & b).sum()), both_wrong=int((~a & ~b).sum()))


def compare(panel, split="val", draws=2000, *, groups=None, rows=None):
    """Use the same rows or sequence clusters across all fixed models and seeds."""
    complete = {v: fits for v, fits in panel.items() if set(fits) == set(SEEDS)}
    pairs = [(f"{a} − {b}", a, b) for a, b in CONTRASTS if a in complete and b in complete]
    if not pairs:
        return []
    first = next(iter(complete.values()))[0]
    task = first.extra_fields["identity"]["inputs"]["targets"]["task"]
    truth = observations(first, split)[0]
    if groups is not None and np.shape(groups) != truth.shape:
        raise ValueError("One group per evaluation row required")
    pick = slice(None) if rows is None else np.asarray(rows)
    predictions, scores = {}, {}
    for v, fits in complete.items():
        obs = [observations(fits[i], split) for i in SEEDS]
        if any(not np.array_equal(y, truth) for y, _, _ in obs):
            raise ValueError("Paired labels differ")
        predictions[v] = [p for _, p, _ in obs]
        scores[v] = np.array([train.score_rows(task, truth[pick], p[pick])
                              for p in predictions[v]])
    rows = train.seed_averaged_bootstrap(task, truth, predictions, pairs, draws=draws,
                                         seed=42, require_finite=True, groups=groups, rows=rows)
    for row, (_, a, b) in zip(rows, pairs, strict=True):
        delta = scores[a] - scores[b]
        row.update(candidate=a, reference=b, seed_differences=delta.tolist(),
                   seed_sd=delta.std(ddof=1), minimum=delta.min(), maximum=delta.max(),
                   wins=int((delta > 0).sum()) if np.isfinite(delta).all() else None,
                   unit="sequence" if groups is not None else "row", draws=draws)
        if task == "classification":
            row["errors"] = [error_counts(truth[pick], x[pick], y[pick])
                             for x, y in zip(predictions[a], predictions[b], strict=True)]
    return rows


def restore(folder, streams, fit, device, verification=None):
    """Reconstruct only the selected checkpoint from matching local cache contents."""
    identity = run_identity.identity_for_streams(streams, fit.variant, train.TrainConfig(**fit.config),
                                                 verification=verification)
    if identity != fit.extra_fields["identity"]:
        raise ValueError("Row order, split, model or cache identity changed")
    artifact = fit.extra_fields["model_artifact"]
    if Path(artifact["file"]).name != artifact["file"]:
        raise ValueError("Expected a sibling weight file")
    path = Path(folder) / artifact["file"]
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != artifact["sha256"]:
            raise ValueError(f"Weight checksum mismatch in {path}")
        f.seek(0)
        saved = torch.load(f, map_location="cpu", weights_only=True)
    if (saved["format"] != "fusion-state-dict-v1" or saved["identity"] != identity
            or saved["best_epoch"] != fit.best_epoch or saved["variant"] != fit.variant):
        raise ValueError("Checkpoint does not match this selected fit")
    model = blf.build(streams, fit.variant, channels=fit.config["channels"], tconv=fit.config["tconv"])
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.to(device).eval()
