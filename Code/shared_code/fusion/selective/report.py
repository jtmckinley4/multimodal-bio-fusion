"""Paired sequence/partner comparisons. The same resampled rows are used for all seeds."""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from .training import score


def holm(pvalues):
    adjusted = {}
    current = 0.0
    for i, key in enumerate(sorted(pvalues, key=pvalues.get)):
        current = max(current, min(1.0, pvalues[key] * (len(pvalues) - i)))
        adjusted[key] = current
    return adjusted


def read_panel(folder, arms, split="val"):
    if split not in ("val", "test"):
        raise ValueError("Choose val or test")
    suffix = "" if split == "val" else "-test"
    panel = {}
    reference = None
    for arm in arms:
        fits = []
        for seed in range(3):
            path = Path(folder) / f"seed{seed}" / f"{arm}{suffix}.json"
            record = json.loads(path.read_text())
            identity = dict(record["identity"])
            identity["settings"] = dict(identity["settings"])
            actual = identity["settings"].pop("seed")
            if (actual, record["arm"], record["split"]) != (seed, arm, split):
                raise ValueError(f"Mislabeled evidence in {path}")
            r = record["result"]
            key = (identity, r["rows"], r["groups"], r["truth"])
            if reference is not None and reference != key:
                raise ValueError("Inputs, configuration or evaluation rows differ")
            reference = key
            if not np.isclose(
                score(identity["task"], r["truth"], r["predictions"]), r["score"]
            ):
                raise ValueError("Saved score differs from predictions")
            fits.append(record)
        panel[arm] = fits
    return panel


def compare(
    panel, pairs, *, draws=2000, seed=42, primary=(), margin=None, minimum=None
):
    """Estimate paired score differences with trained models held fixed.

    Resample whole groups together across methods and seeds. Average the
    paired seed differences within each draw. The interval describes
    uncertainty from the sampled groups. Report variation across training
    seeds separately. Holm adjustment covers only the declared test family.
    """
    first = next(iter(panel.values()))[0]
    task = first["identity"]["task"]
    result = first["result"]
    y = np.asarray(result["truth"])
    grouped = defaultdict(list)
    for i, g in enumerate(result["groups"]):
        grouped[g].append(i)
    units = list(grouped.values())
    predictions = {
        a: [np.asarray(f["result"]["predictions"]) for f in runs]
        for a, runs in panel.items()
    }
    if "D" in panel:
        # Disable routing with D's fitted predictor intact. A separately
        # trained concatenation model also changes the predictor weights.
        predictions["D disabled"] = [
            np.asarray(f["result"]["forced_null"]) for f in panel["D"]
        ]

    def scores(ids):
        return {
            a: np.array([score(task, y[ids], p[ids]) for p in ps])
            for a, ps in predictions.items()
        }

    full = scores(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boot = {p: [] for p in pairs}
    if len(units) >= 20:
        for _ in range(draws):
            ids = np.concatenate(
                [units[j] for j in rng.integers(len(units), size=len(units))]
            )
            sample = scores(ids)
            for a, b in pairs:
                d = (sample[a] - sample[b]).mean()
                if np.isfinite(d):
                    boot[a, b].append(d)
    tests, rows = {}, {}
    for a, b in pairs:
        d = full[a] - full[b]
        row = dict(
            first=a,
            reference=b,
            groups=len(units),
            seed_differences=d.tolist(),
            mean=float(d.mean()),
            valid_draws=len(boot[a, b]),
            interval=None,
        )
        rows[a, b] = row
        if (a, b) == ("T3", "T0") and all(f["result"]["all_null"] for f in panel[a]):
            row["status"] = "All corrections declined"
            continue
        if len(boot[a, b]) >= 0.95 * draws and draws > 0:
            values = np.asarray(boot[a, b])
            low, high = np.quantile(values, [0.025, 0.975])
            row["interval"] = [float(low), float(high)]
            if minimum is not None:
                row["clears_minimum_and_positive"] = bool(
                    low > 0 and d.mean() >= minimum
                )
            if (
                margin is not None
                and (a, b) == ("D", "A1")
                and task == "classification"
            ):
                row["noninferior"] = bool(low > -margin)
            if (a, b) in primary:
                tests[a, b] = (
                    1 + int((abs(values - d.mean()) >= abs(d.mean())).sum())
                ) / (len(values) + 1)
    if set(primary) == set(tests):
        for pair, p in holm(tests).items():
            rows[pair]["holm_p"] = p
    return list(rows.values())


def matched_updates(mina, github, arm):
    """Pair two read_panel outputs. Only the projection update may differ."""
    from .redundancy import REVISION

    if arm not in ("R2", "R3") or len(mina[arm]) != 3 or len(github[arm]) != 3:
        raise ValueError("Expected two complete R2 or R3 panels")
    for seed, (a, b) in enumerate(zip(mina[arm], github[arm])):
        expected = dict(a["identity"])
        settings = expected["settings"]
        if (not settings.get("mina_regbn") or settings.get("regbn_update", "mina") != "mina"
                or settings["seed"] != seed or a["arm"] != b["arm"] or a["arm"] != arm):
            raise ValueError("Expected matching flattened RegBN arms and seeds")
        expected.update(settings=dict(settings, regbn_update="github"), update_revision=REVISION)
        if (expected != b["identity"] or a["split"] != b["split"]
                or any(a["result"][k] != b["result"][k] for k in ("rows", "groups", "truth"))):
            raise ValueError("Update comparison differs in source, settings, inputs or evaluation rows")
    return {"GitHub": github[arm], "Mina": mina[arm]}


def verify_cutoff(fit):
    """Reconstruct the selected validation cutoff without invoking the Torch calibrator."""
    if fit["split"] != "val" or fit["arm"] not in ("T3", "T4", "D"):
        raise ValueError("Use the T3, T4 or D validation record only")
    selected = fit["best_epoch"]
    history = fit["history"]
    if selected != max(range(len(history)), key=lambda i: history[i]["validation"]):
        raise ValueError("Selected epoch differs from the first maximum validation score")
    epoch = history[selected]
    if "validation_margins" not in epoch:
        return {"Status": "Margins not recorded"}
    margins = np.asarray(epoch["validation_margins"], dtype=np.float64)
    rate = epoch["expected_validation_null"]
    routes = fit["result"]["routes"]
    n = sum(map(len, routes))
    if not n or margins.shape != (n,) or not np.isfinite(margins).all() or not 0 <= rate <= 1:
        raise ValueError("Invalid calibration target or validation margins")

    # Earlier records can verify the rank only against the recorded target.
    verified_rate = None
    if "validation_null_probabilities" in epoch:
        probs = np.asarray(epoch["validation_null_probabilities"], dtype=np.float64)
        if probs.shape != (n,) or not np.all((0 <= probs) & (probs <= 1)):
            raise ValueError("Invalid validation NULL probabilities")
        verified_rate = float(probs.mean())
        if not np.isclose(verified_rate, rate, rtol=1e-12, atol=0):
            raise ValueError("Validation NULL probabilities disagree with the saved target")

    # Use the recorded rate for the exact rank at integer boundaries, where
    # NumPy and Python can differ in the final bit of their sums.
    # Select the order statistic directly. A zero target uses the same float32
    # subtraction as the stored model buffer, with no rank to select.
    rank = int(np.ceil(n * rate))
    cutoff = float(np.partition(margins, rank - 1)[rank - 1] if rank else
                   np.float32(margins.min()) - np.float32(1))
    if cutoff != fit["offset"]:
        raise ValueError(f"Reconstructed cutoff {cutoff} differs from saved {fit['offset']}")
    return {
        "Status": "Verified" if verified_rate is not None else "Cutoff only",
        "Epoch": selected + 1, "Blocks": n, "Target": rate, "Recomputed target": verified_rate,
        "Rank": rank or "Below minimum", "Recomputed": cutoff, "Saved": fit["offset"],
        "At or below cutoff": int(np.count_nonzero(margins <= cutoff)),
    }


def diagnostics(fits):
    """Route counts and budget by modality and candidate count, plus cross-seed agreement."""
    result = []
    for fit in fits:
        buckets = defaultdict(list)
        r = fit["result"]
        for i, row in enumerate(r["routes"]):
            for m, j, length, selected, cost, norm, training_cost in row:
                buckets[m, j].append((i, length, selected, cost, norm, training_cost))
        for (m, j), items in buckets.items():
            ids = np.unique([v[0] for v in items])
            choice = Counter(
                n for _, _, selected, _, _, _ in items for n, _ in selected
            )
            task = fit["identity"]["task"]
            y = np.array(r["truth"])[ids]
            result.append(
                dict(
                    seed=fit["identity"]["settings"]["seed"],
                    stream=m,
                    candidates=j,
                    blocks=len(items),
                    rows=len(ids),
                    partners=dict(choice),
                    score=score(task, y, np.array(r["predictions"])[ids])
                    if len(np.unique(y, axis=0)) > 1
                    else None,
                    null_rate=sum(not v[2] for v in items) / len(items),
                    block_lengths=dict(Counter(v[1] for v in items)),
                    inference_pairs=sum(v[3] for v in items),
                    mean_correction_norm=float(np.mean([v[4] for v in items])),
                    candidate_pairs=sum(v[5] for v in items),
                )
            )
    agreement = []
    for a, b in combinations(fits, 2):
        routes = [[v[3] for row in f["result"]["routes"] for v in row] for f in (a, b)]
        if routes[0] and len(routes[0]) == len(routes[1]):
            agreement.append(sum(x == y for x, y in zip(*routes)) / len(routes[0]))
    return result, agreement


def partition_panel(folders, split="val"):
    """Match the D fits across partitions. Permit only the boundary policy to differ."""
    panel = {}
    base = None
    for label, folder in folders.items():
        fits = read_panel(folder, ["D"], split)["D"]
        for fit in fits:
            identity = dict(fit["identity"])
            cfg = dict(identity.pop("settings"))
            if label != cfg["policy"] + ("-random" if cfg["randomized"] else ""):
                raise ValueError("Partition label differs from fit settings")
            for key in ("policy", "randomized", "seed"):
                cfg.pop(key)
            r = fit["result"]
            match = (identity, cfg, r["truth"], r["groups"], r["rows"])
            if base is not None and match != base:
                raise ValueError("Partition comparison changed the cohort or recipe")
            base = match
        panel[label] = fits
    return panel


def block_effects(fit):
    """One entry per query, keyed by observation, stream and block position."""
    result = fit["result"]
    norms = result.get("query_norms")
    widths = fit["identity"]["widths"]
    effects = {}
    for i, (row_id, routes) in enumerate(zip(result["rows"], result["routes"], strict=True)):
        lengths = defaultdict(list)
        for m, _, length, *_ in routes:
            lengths[m].append(length)
        positions = Counter()
        for k, (m, j, length, selected, cost, norm, _) in enumerate(routes):
            # E stores selected cost in both budget fields. Recover the dense
            # reference from valid lengths for every other stream, for D and E alike.
            partners = {n: sizes for n, sizes in lengths.items() if n != m}
            layout = tuple(sorted((n, len(sizes)) for n, sizes in partners.items()))
            dense = length * sum(sum(sizes) for sizes in partners.values())
            if j != sum(n for _, n in layout) or dense <= 0 or length <= 0:
                raise ValueError("Incomplete candidate layout")
            choice = tuple(sorted((n, b) for n, b in selected))
            if (any(n not in partners or not 0 <= b < len(partners[n]) for n, b in choice)
                    or cost != length * sum(partners[n][b] for n, b in choice)
                    or not np.isfinite(norm) or norm < 0 or (not choice and norm != 0)):
                raise ValueError("Invalid route, attention budget or correction")
            base = None if norms is None else norms[i][k]
            if base is not None and (not np.isfinite(base) or base < 0):
                raise ValueError("Invalid normalized input norm")
            key = (row_id, m, positions[m])
            positions[m] += 1
            if key in effects:
                raise ValueError("Duplicate query block")
            effects[key] = dict(
                layout=layout, length=length, choice=choice, cost=cost, dense=dense,
                rms=norm / np.sqrt(length * widths[m]), relative=norm / base if base else None,
            )
        if norms is not None and len(norms[i]) != len(routes):
            raise ValueError("Mismatched query norm count")
    if norms is not None and len(norms) != len(result["rows"]):
        raise ValueError("Mismatched query rows")
    return effects


def route_summary(fit, effects):
    """Summarize the selected epoch and the saved evaluation, without recalibrating."""
    epoch = fit["history"][fit["best_epoch"]]
    counts = fit["training_counts"]
    for stream in ["All", *counts]:
        items = [v for (_, m, _), v in effects.items() if stream in ("All", m)]
        training = [c for m, c in counts.items() if stream in ("All", m)]
        total = sum(sum(c.values()) for c in training)
        null = sum(c.get("NULL", 0) for c in training)
        active = sum(bool(v["choice"]) for v in items)
        selected = sum(v["cost"] for v in items)
        dense = sum(v["dense"] for v in items)
        ratios = [v["relative"] for v in items if v["relative"] is not None]
        yield {
            "Seed": fit["identity"]["settings"]["seed"], "Stream": stream,
            "Training NULL": null / total if total else None,
            "Validation target": epoch.get("expected_validation_null") if stream == "All" else None,
            "Inference NULL": (len(items) - active) / len(items),
            "Active": active, "Blocks": len(items), "Active rate": active / len(items),
            "Mean RMS": float(np.mean([v["rms"] for v in items])),
            "Mean relative norm": float(np.mean(ratios)) if ratios else None,
            "Defined ratios": len(ratios), "Selected pairs": selected, "Dense pairs": dense,
            "Reduction (%)": 100 * (1 - selected / dense),
        }


def active_agreement(effects_by_seed):
    """Compare matched queries. Chance preserves each seed's active choice frequencies."""
    for (a, left), (b, right) in combinations(effects_by_seed.items(), 2):
        if left.keys() != right.keys():
            raise ValueError("Unmatched query blocks across seeds")
        strata = defaultdict(list)
        same_activity = 0
        for key, x in left.items():
            y = right[key]
            if (x["layout"], x["length"]) != (y["layout"], y["length"]):
                raise ValueError("Different block boundaries across seeds")
            u, v = x["choice"], y["choice"]
            same_activity += bool(u) == bool(v)
            if u and v:
                strata[key[1], x["layout"]].append((u, v))
        joint = sum(map(len, strata.values()))
        matches = sum(u == v for pairs in strata.values() for u, v in pairs)
        expected = 0.0
        for pairs in strata.values():
            ca, cb = map(Counter, zip(*pairs))
            expected += sum(n * cb[k] for k, n in ca.items()) / len(pairs)
        yield {
            "Seeds": (a, b), "Queries": len(left), "Activity agreement": same_activity / len(left),
            "Both active": joint, "Active agreement": matches / joint if joint else None,
            "Expected by chance": expected / joint if joint else None,
            "Adjusted agreement": (matches - expected) / (joint - expected) if expected < joint else None,
        }
