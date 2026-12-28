"""Read-only diagnostics for the Stage 4 partition comparison. No model execution."""

from collections import Counter, defaultdict
from itertools import accumulate

import numpy as np

from shared_code.fusion.selective import report, training, transcripts
from shared_code.fusion.selective.blocks import partition


def m6pr_partitions(layout, row_id, target):
    """Use the prepared cohort index for the same shuffle as Trial.load."""
    n = layout.sequence_length
    cds = (layout.cds_start, layout.cds_end)
    tokens = [(i, i + 1) for i in range(n)]
    spans = {"P1": partition(n, target)}
    for label, seed in (("P3", None), ("P3-random", 42 + row_id)):
        spans[label] = partition(n, target, policy="P3", tokens=tokens, cds=cds, shuffle_seed=seed)
    return spans


def cut_stats(lengths, reference, layout=None):
    """Count internal cuts moved relative to the unshuffled rule, excluding sequence ends."""
    if sorted(lengths) != sorted(reference):
        raise ValueError("Randomization must preserve every block length")
    cuts = set(accumulate(lengths[:-1]))
    original = set(accumulate(reference[:-1]))
    counts = Counter(sequences=1, cuts=len(original), moved=len(original - cuts),
                     unchanged=int(cuts == original))
    if layout is not None:
        if sum(lengths) != layout.sequence_length:
            raise ValueError("RNA blocks do not cover the annotated transcript")
        for name, x in (("start", layout.cds_start), ("end", layout.cds_end)):
            if 0 < x < layout.sequence_length:
                counts[name + "_eligible"] = 1
                counts[name + "_preserved"] = int(x in cuts)
    return counts


def matched_layouts(fit, directory):
    """Rebuild the runner's filtered transcript index before joining any annotations."""
    identity, result = fit["identity"], fit["result"]
    cohort, splits, _ = transcripts.prepare(identity["case"], directory)
    ids = splits[fit["split"]]
    if (identity["inputs"]["source"] != cohort.identity["sha256"]
            or ids != result["rows"] or [cohort.groups[i] for i in ids] != result["groups"]):
        raise ValueError("Transcript identity, split or groups differ from the saved fit")
    return {i: cohort.layouts[i] for i in ids}


def region_rates(fit, layouts):
    """Assign a query's NULL decision to each covered RNA nucleotide, including mixed blocks."""
    counts, declined = Counter(), Counter()
    result = fit["result"]
    for i, routes in zip(result["rows"], result["routes"], strict=True):
        layout = layouts[i]
        a, b, n = layout.cds_start, layout.cds_end, layout.sequence_length
        left = 0
        for stream, _, size, choice, *_ in routes:
            if stream != "R":
                continue
            right = left + size
            for label, lo, hi in (("5′ UTR", 0, a), ("CDS", a, b), ("3′ UTR", b, n)):
                overlap = max(0, min(right, hi) - max(left, lo))
                counts[label] += overlap
                if not choice:
                    declined[label] += overlap
            left = right
        if left != n:
            raise ValueError("RNA route lengths do not match transcript coordinates")
    for label, total in counts.items():
        yield {"Region": label, "Nucleotides": total, "NULL nucleotides": declined[label],
               "NULL rate": declined[label] / total if total else None}


def boundary_summary(policies, alternative, layouts=None):
    """Boundaries are seed-independent. Compare the same rows in each policy once."""
    reference = policies[alternative][0]["result"]
    for label, fits in policies.items():
        result = fits[0]["result"]
        totals = defaultdict(Counter)
        for i, routes, baseline in zip(result["rows"], result["routes"], reference["routes"], strict=True):
            for stream in {r[0] for r in baseline}:
                lengths = [r[2] for r in routes if r[0] == stream]
                original = [r[2] for r in baseline if r[0] == stream]
                layout = layouts[i] if layouts is not None and stream == "R" else None
                shuffled = label == alternative + "-random"
                totals[stream].update(cut_stats(lengths, original if shuffled else lengths, layout))
        for stream, t in sorted(totals.items()):
            yield {"Policy": label, "Stream": stream, "Sequences": t["sequences"],
                   "Internal cuts": t["cuts"], "Moved cuts": t["moved"] if shuffled else None,
                   "Moved fraction": t["moved"] / t["cuts"] if shuffled and t["cuts"] else None,
                   "Unchanged fraction": t["unchanged"] / t["sequences"] if shuffled else None,
                   **{f"CDS {edge} preserved": t[edge + "_preserved"] / t[edge + "_eligible"]
                      if t[edge + "_eligible"] else None for edge in ("start", "end")}}

def summarize(fits):
    """Summarize one policy at a time to avoid retaining all policies' token records."""
    routes, costs, scores = [], [], []
    effects = {}
    for fit in fits:
        seed = fit["identity"]["settings"]["seed"]
        result = fit["result"]
        blocks = effects[seed] = report.block_effects(fit)
        for summary in report.route_summary(fit, blocks):
            stream = summary["Stream"]
            accepted = [v["rms"] for (_, m, _), v in blocks.items()
                        if v["choice"] and stream in ("All", m)]
            summary["Accepted RMS"] = float(np.mean(accepted)) if accepted else None
            routes.append(summary)

        history = fit["history"]
        seconds = sum(h["training_seconds"] for h in history)
        pairs = [h.get("candidate_token_pairs") for h in history]
        total = sum(pairs) if None not in pairs else None
        peak = max((h["peak_allocated"] for h in history if h["peak_allocated"] is not None), default=None)
        costs.append({"Seed": seed, "Epochs": len(history), "Training (s)": seconds,
                      "s/epoch": seconds / len(history), "Training pairs": total,
                      "Pairs/epoch": total / len(history) if total is not None else None,
                      "Evaluation (s)": fit["evaluation_seconds"],
                      "Peak GPU GiB": peak / 2**30 if peak is not None else None})

        disabled = None
        if result.get("forced_null") is not None:
            pred = np.asarray(result["forced_null"])
            if pred.shape != np.shape(result["predictions"]) or not np.isfinite(pred).all():
                raise ValueError("Invalid forced-NULL predictions")
            value = training.score(fit["identity"]["task"], np.asarray(result["truth"]), pred)
            if np.isfinite(value):
                disabled = float(value)
                if "forced_null_score" in result and not np.isclose(disabled, result["forced_null_score"]):
                    raise ValueError("Forced-NULL score disagrees with saved predictions")
        scores.append({"Seed": seed, "D": result["score"], "D forced NULL": disabled,
                       "D minus forced NULL": result["score"] - disabled if disabled is not None else None})
    return routes, costs, scores, list(report.active_agreement(effects))
