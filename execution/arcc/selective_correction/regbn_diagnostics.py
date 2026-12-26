"""Read-only RegBN diagnostics for the validation rows in a saved fit."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from . import run
from shared_code.analysis import linear_cka
from shared_code.fusion.selective import inputs, redundancy, training
from shared_code.splits import grouped_folds


def read_weights(folder, case, cfg, arm, seed):
    """Map one checked CPU state at a time. Never read a test or recovery file."""
    if arm not in ("R2", "R3") or not cfg.mina_regbn:
        raise ValueError("Expected a flattened RegBN fit")
    prefix = folder / f"seed{seed}" / arm
    fit = json.loads(prefix.with_suffix(".json").read_text())
    identity = fit["identity"]
    if (fit["arm"] != arm or fit["split"] != "val" or identity["case"] != case
            or identity["settings"] != asdict(replace(cfg, seed=seed))
            or (cfg.regbn_update == "github" and identity["update_revision"] != redundancy.REVISION)):
        raise ValueError("Saved validation fit differs from the selected configuration")
    path = prefix.with_suffix(".pt")
    if inputs.digest(path) != fit["weights_sha256"]:
        raise ValueError(f"Weight checksum mismatch for {path}")
    return fit, torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def projection_change(fit, state):
    """Recover recent batch-to-previous-map distances at the selected epoch."""
    identity = fit["identity"]
    cfg = identity["settings"]
    rows = []
    for stream in identity["widths"]:
        if stream == cfg["anchor"]:
            continue
        key = f"filters.{stream}."
        steps = int(state[key + "updates"])
        first, second = state[key + "moments"].tolist()
        if steps <= 0 or not all(math.isfinite(x) and x >= 0 for x in (first, second)):
            raise ValueError("Invalid projection change history")
        rows.append({"Model": fit["arm"], "Seed": cfg["seed"], "Stream": stream,
                     "Selected epoch (1-based)": fit["best_epoch"] + 1, "Updates": steps,
                     "Recent mean change": first / (1 - 0.9**steps),
                     "Recent RMS change": math.sqrt(second / (1 - 0.99**steps))})
    return rows


def validation_model(fit, state, data, max_factor_bytes=4 * 1024**3):
    """Restore the actual R2/R3 forward path, omitting only exactly zero coefficient rows."""
    identity, result = fit["identity"], fit["result"]
    cfg = identity["settings"]
    ids = data.indices["val"]
    widths = {m: x.size(1) for m, x in data.row(ids[0]).items()}
    if (identity["inputs"] != data.evidence or identity["widths"] != widths
            or identity["cohort"] != run.fingerprint([data.indices, data.groups, data.labels])
            or identity["outputs"] != data.outputs or identity["task"] != data.task
            or result["rows"] != ids or result["groups"] != [data.groups[i] for i in ids]
            or result["truth"] != [data.labels[i] for i in ids]):
        raise ValueError("Cohort, embeddings or validation rows differ from the fit")

    # Coefficients are indexed by training position, not dataset row ID.
    # The stored basis is implicit. Rebuild it from the same training IDs only.
    train = data.indices["train"]
    active = torch.zeros(len(train), dtype=torch.bool)
    keys = [f"filters.{m}.coeff" for m in widths if m != cfg["anchor"]]
    for key in keys:
        coeff = state[key]
        if len(coeff) != len(train):
            raise ValueError("Unexpected number of training coefficients")
        active |= torch.linalg.vector_norm(coeff, ord=float("inf"), dim=1) != 0
    positions = active.nonzero().flatten()
    if not len(positions):
        positions = torch.tensor([0])  # A zero map needs just one zero row.
    size = 4 * len(positions) * sum(cfg["grid"][m] * w for m, w in widths.items())
    if size > max_factor_bytes:
        raise MemoryError(f"Retained factors need {size / 2**30:.2f} GiB. No truncation applied.")
    compact = replace(data, indices={**data.indices, "train": [train[i] for i in positions.tolist()]})
    with torch.random.fork_rng(devices=[]):
        net = redundancy.Redundancy(
            widths, data.outputs, fit["arm"], cfg["anchor"], seed=cfg["seed"],
            lengths=cfg["grid"], cohort=compact, regbn_update=cfg["regbn_update"])
    selected = dict(state)
    for key in keys:
        selected[key] = state[key].index_select(0, positions)
    net.load_state_dict(selected, strict=True, assign=True)
    # Return exactly what the prediction head would receive, including R3's
    # input and output permutations. No predictions or optimizer updates.
    net.predict = torch.nn.Identity()
    return net.eval()


def similarity(x, y):
    """Constant representations have undefined centered kernel alignment."""
    if len(x) < 3 or not np.any(x != x[0]) or not np.any(y != y[0]):
        return None
    return float(linear_cka(x, y))


@torch.inference_mode()
def feature_summary(fit, state, data, *, probe=None):
    """Use valid positions for norms and pooling, with the same rows before and after."""
    net = validation_model(fit, state, data)
    ids = data.indices["val"]
    pooled = {m: [] for m in net.filters}
    conditioning = []
    for batch in training.batches(ids, 8):
        rows = [data.row(i) for i in batch]
        adjusted, _ = net(rows)
        for before, after in zip(rows, adjusted):
            conditioning.append(before[net.anchor].mean(0))
            for m in net.filters:
                x, residual = before[m], after[m]
                denom = x.norm().item()
                ratio = (x - residual).norm().item() / denom if denom else None
                pooled[m].append((ratio, x.mean(0), residual.mean(0)))
    g = torch.stack(conditioning).double().numpy()
    if probe is not None:
        cfg = fit["identity"]["settings"]
        match = run.fingerprint([dict(fit["identity"], settings={k: v for k, v in cfg.items()
                                                                if k != "seed"}), ids])
        if (fit["split"] != "val" or net.anchor != "R" or set(pooled) != {"D", "P"}
                or probe.setdefault("identity", match) != match
                or not np.array_equal(probe.setdefault("RNA", g), g)):
            raise ValueError("Expected matched RNA-conditioned coding validation fits")
        probe["groups"] = np.asarray([data.groups[i] for i in ids])
    summary = []
    for m, values in pooled.items():
        ratios, original, residual = zip(*values)
        valid = [r for r in ratios if r is not None]
        x = torch.stack(original).double().numpy()
        y = torch.stack(residual).double().numpy()
        before, after = similarity(g, x), similarity(g, y)
        if probe is not None:
            targets = probe.setdefault(m, {})
            if not np.array_equal(targets.setdefault("before", x), x):
                raise ValueError("Original target embeddings differ across fits")
            targets[fit["arm"], cfg["seed"]] = y
        summary.append({"Model": fit["arm"], "Seed": fit["identity"]["settings"]["seed"],
                        "Stream": m, "Rows": len(ids), "Zero input norms": len(ids) - len(valid),
                        "Median relative change": float(np.median(valid)) if valid else None,
                        "CKA before": before, "CKA after": after,
                        "CKA change": after - before if None not in (before, after) else None})
    return summary


def ridge_path(x, targets, train, held, penalties):
    """Independent multi-output ridge fits sharing the RNA decomposition only."""
    scale = StandardScaler().fit(x[train])
    u, s, vt = np.linalg.svd(scale.transform(x[train]), full_matrices=False)
    projected = scale.transform(x[held]) @ vt.T
    for name, y in targets.items():
        center = y[train].mean(axis=0)
        coefficients = u.T @ (y[train] - center)
        for alpha in penalties[name]:
            # Unpenalized intercept. Only training rows determine centering and scaling.
            yield name, alpha, center + (projected * (s / (s*s + alpha))) @ coefficients


def ridge_errors(x, targets, groups, alphas, seed):
    """One squared out-of-fold error per validation row and target representation."""
    alphas = tuple(alphas)
    if not alphas or any(not np.isfinite(a) or a <= 0 for a in alphas):
        raise ValueError("Ridge penalties must be finite and positive")
    if (len(groups) != len(x) or not np.isfinite(x).all()
            or any(len(y) != len(x) or not np.isfinite(y).all() for y in targets.values())):
        raise ValueError("Expected finite paired embeddings")
    errors = {name: np.full(len(x), np.nan) for name in targets}
    selected = {name: [] for name in targets}
    for fold, (train, held) in enumerate(grouped_folds(groups, n_splits=5, seed=seed)):
        losses = {name: dict.fromkeys(alphas, 0.) for name in targets}
        for fit, val in grouped_folds(np.asarray(groups)[train], n_splits=3, seed=seed+1+fold):
            for name, alpha, pred in ridge_path(x, targets, train[fit], train[val], losses):
                losses[name][alpha] += np.square(targets[name][train[val]] - pred).sum()
        best = {name: [min(grid, key=grid.get)] for name, grid in losses.items()}
        for name, alpha, pred in ridge_path(x, targets, train, held, best):
            selected[name].append(alpha)
            errors[name][held] = np.square(targets[name][held] - pred).sum(axis=1)
    if any(not np.isfinite(e).all() for e in errors.values()):
        raise ValueError("Missing or nonfinite out-of-fold error")
    return errors, selected


def probe_scores(y, error, group_index, weights):
    """Recenter each bootstrap sample. Pool squared errors over rows and features."""
    # Group sufficient statistics avoid creating a rows x features array per draw.
    centered = y - y.mean(axis=0)
    n = weights.shape[1]
    sums = np.zeros((n, y.shape[1]))
    np.add.at(sums, group_index, centered)
    counts = weights @ np.bincount(group_index, minlength=n)
    total = weights @ np.bincount(group_index, np.square(centered).sum(axis=1), minlength=n)
    total -= np.square(weights @ sums).sum(axis=1) / counts
    loss = weights @ np.bincount(group_index, error, minlength=n)
    variance = total / counts
    score = 1 - np.divide(loss, total, out=np.full_like(loss, np.nan), where=total > 0)
    return score, loss / counts, variance


def paired_probes(probe, alphas, *, fold_seed=42, draws=2000, seed=42):
    """Group bootstrap conditional on saved models, folds and fixed probe predictions."""
    groups = probe["groups"]
    n, index = np.unique(groups, return_inverse=True)
    count = len(n)
    if count < 5:
        raise ValueError("Five folds require at least five sequence groups")
    # First row gives the observed estimate. All remaining rows are matched draws.
    weights = np.ones((1 + (draws if count >= 20 else 0), count))
    rng = np.random.default_rng(seed)
    for row in weights[1:]:
        row[:] = np.bincount(rng.integers(count, size=count), minlength=count)
    detail, summary = [], []
    for stream in ("D", "P"):
        targets = probe[stream]
        errors, penalties = ridge_errors(probe["RNA"], targets, groups, alphas, fold_seed)
        scores = {k: probe_scores(y, errors[k], index, weights) for k, y in targets.items()}
        baseline, loss, var = scores["before"]
        if not np.isfinite(baseline[0]):
            raise ValueError(f"Constant original {stream} features have undefined R²")
        changes = {}
        for arm in ("R2", "R3"):
            deltas = []
            for s in range(3):
                after, residual_loss, _ = scores[arm, s]
                delta = after - baseline
                deltas.append(delta)
                detail.append({"Stream": stream, "Model": arm, "Seed": s,
                               "R² before": baseline[0], "R² after": after[0], "ΔR²": delta[0],
                               "Before error / original variance": loss[0] / var[0],
                               "After error / original variance": residual_loss[0] / var[0],
                               "Penalties before": penalties["before"], "Penalties after": penalties[arm, s]})
            changes[arm] = np.mean(deltas, axis=0)
        changes["R2 minus R3"] = changes["R2"] - changes["R3"]
        for label, values in changes.items():
            valid = values[1:][np.isfinite(values[1:])]
            interval = None
            if draws > 0 and len(valid) >= .95 * draws and np.isfinite(values[0]):
                interval = np.quantile(valid, [.025, .975]).tolist()
            summary.append({"Stream": stream, "Comparison": label, "Mean ΔR²": values[0],
                            "Paired 95% interval": interval, "Groups": count, "Valid draws": len(valid)})
    return detail, summary
