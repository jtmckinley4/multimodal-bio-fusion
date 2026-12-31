"""Supplement Mina's plots with matched validation measurements, never refits."""
from contextlib import nullcontext
from itertools import combinations

import numpy as np
import torch

from .. import blf, train
from .example_fusion import GAUSSIAN, CONTEXT
from .gate_stats import gate_summary
from .panel import ORDER, CENTERED, aligned
from .results import SEEDS
from .visualize_mgelu import curves


def place(model, batch):
    return model.grid(batch.streams["dna"], batch.streams["rna"], batch.streams["prot"],
                      batch.codons, batch.tokens["dna"])


def router_mean(model):
    center = getattr(model.fusion, "router_center", None)
    return None if center is None else center(model.grid)


def mixture(layer, m, streams, mask, center=None):
    """Use the deployed weights-mode convolution. Measure variation within each sequence."""
    act = layer.gates[m].activation
    if layer.variant in CONTEXT:
        h = torch.cat(list(streams.values()), -1)
        h = (h if center is None else h - center).masked_fill(~mask[..., None], 0.)
        pi = act.router(h.transpose(1, 2)).transpose(1, 2).softmax(-1)
        means = (pi * mask[..., None]).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        variation = (pi - means[:, None]).square()[mask].mean()
        weights = pi[mask]
    else:
        weights = act.logits.softmax(-1)[None]
        variation = weights.new_zeros(())
    entropy = -torch.special.xlogy(weights, weights).sum(-1)
    return {"effective_components": entropy.exp().mean().item(),
            "within_sequence_mse": variation.item(),
            **{f"weight_{k}": float(p) for k, p in enumerate(weights.mean(0), 1)}}


def batch_stats(layer, streams, valid, gates, center=None):
    """Keep Mina's per-batch fields and add comparable signed effects for every gate."""
    rows = gate_summary(layer, streams, valid, router_mean=center)
    for row in rows:
        if center is not None:
            row["variant"] = CENTERED
        m = row["modality"]
        mask = valid[m]
        g = gates[m][mask].double()
        h = streams[m][mask].double()
        delta = layer.scales[m].double() * g
        multiplier = 1 + delta
        row.update(frac_gate_negative=(g < 0).double().mean().item(),
                   frac_suppressed=(multiplier.abs() < 1).double().mean().item(),
                   frac_amplified=(multiplier.abs() > 1).double().mean().item(),
                   frac_sign_flip=(multiplier < 0).double().mean().item(),
                   input_sq=h.square().sum().item(), update_sq=(delta*h).square().sum().item())
        if layer.variant in GAUSSIAN:
            row.update(mixture(layer, m, streams, mask, center))
    return rows


def summarize(rows):
    """Pool valid feature counts, second moments and norm components across uneven batches."""
    results = []
    for m in ORDER:
        part = [r for r in rows if r["modality"] == m]
        if not part:
            continue
        weights = np.array([r["n"] for r in part])
        row = {"modality": m, "variant": part[0]["variant"], "n": int(weights.sum())}
        for k in part[0].keys() - {"variant", "modality", "n", "batch", "update_to_input_norm"}:
            values = [r[k] for r in part]
            if k in ("input_sq", "update_sq"):
                row[k] = sum(values)
            elif k == "gate_max":
                row[k] = max(values)
            elif k.endswith("_sd"):
                means = np.array([r[k[:-3]+"_mean"] for r in part])
                var = np.square(values) + np.square(means - np.average(means, weights=weights))
                row[k] = np.sqrt(np.average(var, weights=weights))
            else:
                row[k] = np.average(values, weights=weights)
        row["update_to_input_norm"] = (np.sqrt(row["update_sq"]/row["input_sq"])
                                       if row["input_sq"] else None)
        results.append(row)
    return results


@torch.inference_mode()
def training_means(model, streams, batch_size, device):
    """One scalar per stream, weighted by valid scalar count across the training split."""
    if model.training:
        raise ValueError("Use the fitted model in evaluation mode")
    totals = {m: 0. for m in ORDER}
    counts = {m: 0 for m in ORDER}
    for batch in blf.loader(streams, "train", batch_size=batch_size, shuffle=False):
        x, valid = aligned(*place(model, batch.to(device)))
        _, gates = model.fusion.layer(x, valid, return_gates=True, router_mean=router_mean(model))
        for m in ORDER:
            g = gates[m][valid[m]]
            totals[m] += g.sum(dtype=torch.float64).item()
            counts[m] += g.numel()
    if not all(counts.values()) or not np.isfinite(list(totals.values())).all():
        raise ValueError("Missing or nonfinite training gates")
    return {m: totals[m] / counts[m] for m in ORDER}


def accumulate_variation(state, gates, valid):
    """Keep sufficient statistics per stream, never a sequence-by-feature archive."""
    for m in ORDER:
        mask = valid[m]
        g = gates[m].masked_fill(~mask[..., None], 0.)
        lengths = mask.sum(1, keepdim=True).double()
        sums = g.sum(1, dtype=torch.float64)
        means = sums / lengths.clamp_min(1)
        stats = state.setdefault(m, dict(channel=0., sequence=0., joint=0., positions=0))
        stats["channel"] += sums.sum(0).cpu().numpy()
        stats["sequence"] += (lengths * means.mean(1, keepdim=True).square()).sum().item()
        stats["joint"] += (lengths * means.square().mean(1, keepdim=True)).sum().item()
        stats["positions"] += int(lengths.sum())


def variance_parts(stats, gate_sd):
    """Partition population variance over valid positions and channels, weighting by length."""
    n = stats["positions"]
    channel = stats["channel"] / n
    mean_sq = channel.mean() ** 2
    seq = stats["sequence"] / n - mean_sq
    feature = channel.var()
    joint = stats["joint"] / n - mean_sq
    parts = dict(between_sequences=seq, between_features=feature,
                 sequence_feature=joint - seq - feature, within_sequence=gate_sd**2 - joint)
    # Only round-off can produce negative population variance components.
    if not all(np.isfinite(v) and v >= -1e-10 * max(1., mean_sq + gate_sd**2)
               for v in parts.values()):
        raise ValueError("Gate moments do not reproduce the measured variance")
    return {key: max(0., value) for key, value in parts.items()}


def ablations(model, grid, valid, fused, mask, means=None):
    """Keep the head and scores fixed. Replace all gates with constants or remove updates."""
    base = [grid[m].masked_fill(~valid[m][..., None], 0.) for m in ORDER]
    parts = fused.split([x.size(-1) for x in base], -1)
    if means is not None:
        fixed = [h + model.fusion.layer.scales[m] * (means[m] * h)
                 for m, h in zip(ORDER, base, strict=True)]
        yield "training_mean", model.head(torch.cat(fixed, dim=-1), mask)
    for off in ("none", *ORDER, "all"):
        x = torch.cat([raw if off in (m, "all") else y
                       for m, raw, y in zip(ORDER, base, parts)], dim=-1)
        yield off, model.head(x, mask)


def gaussian_overlap(mu, sigma, weights):
    """Pairwise Bhattacharyya coefficient for univariate normals, independent of labels."""
    for i, j in combinations(range(len(mu)), 2):
        denom = sigma[i]**2 + sigma[j]**2
        affinity = np.sqrt(2*sigma[i]*sigma[j]/denom) * np.exp(-(mu[i]-mu[j])**2/(4*denom))
        yield dict(pair=f"{i+1} / {j+1}", affinity=affinity, weight_i=weights[i],
                   weight_j=weights[j], mu_i=mu[i], mu_j=mu[j], sigma_i=sigma[i], sigma_j=sigma[j])


@torch.inference_mode()
def response_profiles(layer, summaries):
    """Mean raw response and effective multiplier on the same 401 scores for every fit."""
    grid = np.linspace(-3., 3., 401)
    profiles, overlaps = {}, []
    for row in summaries:
        m = row["modality"]
        activation = layer.gates[m].activation
        if layer.variant in GAUSSIAN:
            mu = activation.mu.double().cpu().numpy()
            sigma = activation.log_sigma.float().clamp(-7, 7).exp().double().cpu().numpy()
            # In weights-only mode F is linear in pi, so the mean curve uses mean weights.
            pi = np.array([row[f"weight_{k+1}"] for k in range(len(mu))])
            _, gates, _ = curves(grid, pi[None], mu[None], sigma[None],
                                 bounded=layer.variant.startswith("bounded_"),
                                 pdf=layer.variant == "pdf_mgelu",
                                 centered=layer.variant == "centered_mgelu")
            g = gates[0]
            overlaps.extend(dict(modality=m, **r) for r in gaussian_overlap(mu, sigma, pi))
        else:
            score = torch.as_tensor(grid, device=layer.scales[m].device, dtype=torch.float32)
            g = activation(score).cpu().numpy().astype(float)
        profiles[m] = (g, 1 + row["residual_scale"] * g)
    return profiles, overlaps


def curve_distances(replays):
    """Compare functions rather than component labels for each pair of available seeds."""
    for i, j in combinations(sorted(replays), 2):
        for m in ORDER:
            a, b = (replays[s]["profiles"][m] for s in (i, j))
            raw, effective = np.sqrt(np.mean((np.asarray(a) - np.asarray(b))**2, axis=1))
            yield dict(seeds=f"{i} / {j}", modality=m, gate_rmse=raw, multiplier_rmse=effective)


def intervention_intervals(replays, task, groups, draws=2000):
    """Conditional on the three fitted seeds, resample validation sequences jointly."""
    if set(replays) != set(SEEDS):
        return []
    truth = replays[0]["truth"]
    if np.shape(groups) != truth.shape:
        raise ValueError("One sequence ID per validation prediction required")
    for run in replays.values():
        np.testing.assert_array_equal(run["truth"], truth)
    predictions = {k: [replays[s]["predictions"][k] for s in SEEDS]
                   for k in replays[0]["predictions"]}
    pairs = [(f"intact − {k if k == 'training_mean' else 'disable_' + k}", "none", k) for k in predictions if k != "none"]
    return train.seed_averaged_bootstrap(task, truth, predictions, pairs, groups=groups,
                                         draws=draws, seed=42, require_finite=True)


@torch.inference_mode()
def inspect_validation(model, streams, fit, device, study=None, *, details=None):
    """Reproduce saved validation predictions before interpreting any intervention."""
    layer = model.fusion.layer
    if layer is None or model.training:
        raise ValueError("Select a fitted gate in evaluation mode")
    rows, labels, predictions = [], [], {}
    means = training_means(model, streams, fit.config["batch_size"], device) if details is not None else None
    moments = {}
    center = router_mean(model)
    batches = blf.loader(streams, "val", batch_size=fit.config["batch_size"], shuffle=False)
    for i, batch in enumerate(batches):
        labels.append(batch.labels.numpy())
        grid, mask = place(model, batch.to(device))
        x, valid = aligned(grid, mask)
        capture = study.capture(layer.gates, streams.key, None, valid) if study else nullcontext()
        with capture:
            fused, gates = layer(x, valid, return_gates=True, router_mean=center)
        rows.extend(dict(r, batch=i) for r in batch_stats(layer, x, valid, gates, center))
        if details is not None:
            accumulate_variation(moments, gates, valid)
        for off, logits in ablations(model, x, valid, fused, mask, means):
            y = logits.argmax(1) if streams.task == "classification" else logits.squeeze(-1)
            predictions.setdefault(off, []).append(y.cpu().numpy())
    truth = np.concatenate(labels)
    predictions = {k: np.concatenate(v) for k, v in predictions.items()}
    saved = fit.extra_fields["validation"]
    np.testing.assert_array_equal(truth, saved["truth"])
    np.testing.assert_allclose(predictions["none"], saved["prediction"], atol=1e-5, rtol=1e-4)
    scores = {k: train.score_rows(streams.task, truth, v) for k, v in predictions.items()}
    if not np.isclose(scores["none"], fit.val_score, atol=1e-5):
        raise ValueError("Restored predictions do not reproduce validation performance")
    if details is not None:
        summaries = summarize(rows)
        for r in summaries:
            m = r["modality"]
            r.update(training_mean=means[m], **variance_parts(moments[m], r["gate_sd"]))
        profiles, overlap = response_profiles(layer, summaries)
        details.update(truth=truth, predictions=predictions, summaries=summaries,
                       profiles=profiles, overlap=overlap)
    if details is not None:
        names = {"none": "intact", "training_mean": "training_mean"}
        return rows, [{"intervention": names.get(k, f"disable_{k}"), "score": v,
                       "intact_minus_intervention": scores["none"] - v} for k, v in scores.items()]
    return rows, [{"disabled": k, "score": v, "intact_minus_disabled": scores["none"] - v}
                  for k, v in scores.items()]
