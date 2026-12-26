"""RPI2241 sensitivity intervals for a matched panel from report.read_panel."""

import json
from pathlib import Path

import numpy as np

from shared_code.fusion import pair_sources, pair_study, pair_tasks
from shared_code.fusion.selective.inputs import digest


def partner_groups(record, table):
    """Recover both exact-sequence groups in the saved prediction order."""
    identity, result = record["identity"], record["result"]
    held = {"rpi-rna": "left", "rpi-protein": "right"}[identity["case"]]
    evidence = identity["inputs"]
    frame = pair_sources.read_pair_dataset(table)
    split = pair_tasks.disjoint_split(frame, held_out=held, seed=42)
    registry = Path(__file__).resolve().parents[1] / "partner_tasks/input-identity.json"
    reference = json.loads(registry.read_text())
    if (
        identity["task"] != "binding" or evidence["held"] != held
        or evidence["split_seed"] != 42 or record["split"] not in ("val", "test")
        or pair_study.table_record(frame) != reference["table"]
        or pair_study.split_record(split) != reference["recorded_splits"][held]
        or {p.name: digest(p) for p in Path(table).iterdir() if p.is_file()} != evidence["source"]
    ):
        raise ValueError("RPI2241 inputs differ from the saved or registered split")
    ids = split["indices"][record["split"]]
    groups = {side: frame.groups(side)[ids] for side in ("left", "right")}
    if (
        result["rows"] != ids.tolist()
        or result["truth"] != frame.pairs.label.iloc[ids].tolist()
        or result["groups"] != groups[held].tolist()
    ):
        raise ValueError("Saved rows, labels or held-out groups differ from RPI2241")
    return groups["left"], groups["right"]


def two_way(panel, pairs, rna, protein, *, draws, seed):
    """Paired pigeonhole bootstrap. Leave primary tests and point estimates alone."""
    y = np.asarray(next(iter(panel.values()))[0]["result"]["truth"])
    if y.ndim != 1 or not np.array_equal(np.unique(y), [0, 1]):
        raise ValueError("Expected binary labels with both classes present")
    axes = []
    for groups in (rna, protein):
        if np.shape(groups) != y.shape:
            raise ValueError("One sequence group per partner and observation is required")
        levels, codes = np.unique(groups, return_inverse=True)
        axes.append((len(levels), codes))

    # Sort once per fit. Equal scores share a bin so tied pairs get half credit.
    bins = {}
    for arm in dict.fromkeys(a for pair in pairs for a in pair):
        fits = panel["D" if arm == "D disabled" else arm]
        key = "forced_null" if arm == "D disabled" else "predictions"
        bins[arm] = []
        for fit in fits:
            scores = np.asarray(fit["result"][key]).reshape(-1)
            if scores.shape != y.shape or not np.isfinite(scores).all():
                raise ValueError("Expected one finite score per pair")
            bins[arm].append(np.unique(scores, return_inverse=True)[1])

    rng = np.random.default_rng(seed)
    samples = {pair: [] for pair in pairs}
    nr, np_ = (n for n, _ in axes)
    if min(nr, np_) >= 20:
        for _ in range(draws):
            weights = np.ones(len(y))
            for n, codes in axes:
                counts = np.bincount(rng.integers(n, size=n), minlength=n)
                weights *= counts[codes]
            positive, negative = weights * y, weights * (1 - y)
            total = positive.sum() * negative.sum()
            if total == 0:
                continue

            def auc(rank):
                pos = np.bincount(rank, weights=positive)
                neg = np.bincount(rank, weights=negative)
                return pos @ (neg.cumsum() - 0.5 * neg) / total

            scores = {a: np.array([auc(r) for r in ranks]) for a, ranks in bins.items()}
            for a, b in pairs:
                samples[a, b].append((scores[a] - scores[b]).mean())

    return [
        {"RNA groups": nr, "Protein groups": np_, "Two-way valid draws": len(values),
         "Two-way 95%": np.quantile(values, [0.025, 0.975]).tolist()
         if values and len(values) >= 0.95 * draws else None}
        for values in samples.values()
    ]
