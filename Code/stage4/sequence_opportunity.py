"""Retrospective comparison of matched test predictions. Run from repo root with
python -m Code.stage4.sequence_opportunity > opportunity.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from Code.shared_code import datasets
from Code.shared_code.fusion.run_identity import array_record, _rows_record

ROOT = Path("Code/stage4/results")
SWAPS = ROOT / "newton_h100_seeds012"
SEEDS = range(3)


def load_panel(benchmark, directory, positions, rows=None, preparation=None):
    """Require the same ordered observations even for repeated targets."""
    result = {}
    classification = benchmark == "ecoli_proteins"
    row_id = _rows_record(rows, ("sequence", "length")) if rows is not None else None
    target = None
    for path in sorted(directory.rglob("*.json")):
        if rows is not None and preparation is None and not path.name.startswith(benchmark + "__"):
            continue
        if "__mil__" in path.name:
            continue
        fit = json.loads(path.read_bytes())
        inputs = fit["identity"]["inputs"]
        seed = fit["config"]["seed"]
        assert seed in SEEDS and fit["benchmark"] == benchmark
        assert inputs["splits"]["test"] == array_record(positions, np.int64)
        if rows is not None:
            assert row_id == inputs["rows"]
        else:
            assert inputs["cohort_sha256"] == preparation["cohort"]["sha256"]
            assert inputs["preparation_sha256"] == preparation["sha256"]
        y = np.asarray(fit["test_truth"])
        record = inputs["split_targets"]["test"]
        assert array_record(y, record["dtype"]) == record
        if target is None:
            target = y
        assert np.array_equal(y, target)
        p = np.asarray(fit["test_prediction"])
        assert p.shape == y.shape == (len(positions),) and np.isfinite(p).all()
        score = (p == y).mean() if classification else spearmanr(y, p).statistic
        assert np.isclose(score, fit["test_score"], atol=1e-7, rtol=0), path
        key = path.parent.name
        if preparation is None:
            key = ("original" if key == benchmark else key) + "/" + fit["variant"]
        series = result.setdefault(key, {})
        assert seed not in series
        series[seed] = (fit["val_score"], p)
    assert all(set(s) == set(SEEDS) for s in result.values())
    return target, result


def analyze(y, models, names, groups, features, classification):
    # The first three names are the reference, concatenation and attention.
    p = np.array([[models[k][s][1] for s in SEEDS] for k in names])
    if classification:
        loss = (p != y).astype(float)
        disagreement = np.any(p[3:] != p[0], axis=0)
    else:
        ranks = rankdata(p, axis=-1)
        loss = abs(ranks - rankdata(y)) / len(y)
        spread = np.ptp(ranks[[0, *range(3, len(names))]], axis=0)
        disagreement = spread > np.median(spread, axis=1, keepdims=True)
    ref, concat, attention = loss[:3]
    out = dict(rows=len(y), groups=len(set(groups)), models=names.copy(), scores={})
    for k, pred in zip(names, p):
        out["scores"][k] = [float((v == y).mean() if classification else
                                  spearmanr(y, v).statistic) for v in pred]
    masks = {"individual_disagreement": disagreement}
    for key, x in features.items():
        masks[key] = np.broadcast_to(x > np.median(x), ref.shape)

    def counts(mask):
        return mask.sum(axis=1).tolist()

    def compare(a, b):
        win, harm = a < b, a > b
        return dict(wins=counts(win), harms=counts(harm),
                    wins_all=int(win.all(axis=0).sum()), harms_all=int(harm.all(axis=0).sum()),
                    independent_expected=float(len(y)*win.mean(axis=1).prod()))

    out["other_individuals"] = {k: compare(v, ref) for k, v in zip(names[3:], loss[3:])}
    other = loss[3:].min(axis=0)
    out["any_other"] = compare(other, ref)
    out["concat"] = compare(concat, ref)
    out["attention"] = compare(attention, concat)
    out["both_improve_over_reference"] = counts((concat < ref) & (attention < ref))
    out["attention_only_over_reference"] = counts((concat >= ref) & (attention < ref))
    out["concat_only_over_reference"] = counts((attention >= ref) & (concat < ref))
    out["attention_unique"] = compare(attention, np.minimum.reduce([other, ref, concat]))
    out["concat_unique"] = compare(concat, np.minimum.reduce([other, ref, attention]))
    out["oracle_loss"] = np.min(loss[:3], axis=0).mean(axis=1).tolist()
    out["fixed_losses"] = loss[:3].mean(axis=2).tolist()
    # These two fixed rules use no labels. The rank spread depends on cohort composition.
    out["switch_scores"] = {}
    for key, low, high in [("individual_to_concat", 0, 1), ("concat_to_attention", 1, 2)]:
        mixed = np.where(disagreement, p[high], p[low])
        out["switch_scores"][key] = [float((v == y).mean() if classification else
                                           spearmanr(y, v).statistic) for v in mixed]
    out["strata"] = {}
    for name, high in masks.items():
        out["strata"][name] = {}
        for at, mask in [("low", ~high), ("high", high)]:
            out["strata"][name][at] = dict(n=counts(mask))
            for key, gain in [("concat", ref-concat), ("attention", concat-attention)]:
                out["strata"][name][at][key] = [
                    float(g[m].mean()) if m.any() else None for g, m in zip(gain, mask)]
    # Hold the ranks and strata fixed. Resample entire groups jointly across seeds.
    _, ids = np.unique(np.asarray(groups), return_inverse=True)
    n = ids.max() + 1
    rng = np.random.default_rng(39)
    sums = []
    for mask in (disagreement, ~disagreement):
        for x in (mask, mask * (ref - concat), mask * (concat - attention)):
            sums.extend(np.bincount(ids, weights=t) for t in x)
    grouped = np.array(sums).T
    totals = np.vstack([grouped[rng.integers(n, size=(50, n))].sum(axis=1)
                        for _ in range(20)]).reshape(1000, 2, 3, 3)
    if (totals[:, :, 0] > 0).all():
        means = (totals[:, :, 1:] / totals[:, :, :1]).mean(axis=-1)
        out["high_minus_low_ci"] = np.percentile(
            means[:, 0] - means[:, 1], [2.5, 97.5], axis=0).T.tolist()
    return out


def main():
    if not __debug__:
        raise RuntimeError("Identity checks require assertions enabled")
    output = {}
    for benchmark in ("ecoli_proteins", "cov_vac_degradation", "fungal_expression",
                      "mrna_stability", "grouped", "half-life"):
        if benchmark == "half-life":
            root = ROOT / "region_aware_half_life_matched/rnahl-human"
            prep = json.loads((root / "preparation.json").read_bytes())
            idx = prep["positions"]["test"]
            groups = np.asarray(prep["cohort"]["groups"])[idx]
            y, fits = load_panel("rnahl-human", root / "fits", idx, preparation=prep)
            names = ["rnafm__native__" + k + "__true" for k in
                     ("rna_only", "concat", "attention_cds")] + ["esm2_8m__native__protein_only"]
            output[benchmark] = analyze(y, fits, names, groups, {}, False)
            names[1] = "rnafm__native__concat_mask__true"
            output["half-life-mask"] = analyze(y, fits, names, groups, {}, False)
            continue
        grouped = benchmark == "grouped"
        b = "mrna_stability" if grouped else benchmark
        rows = datasets.blf_benchmark_rows(b)
        root = ROOT / "grouped_stability_v1"
        split = json.loads((root / "split.json").read_bytes()) if grouped else None
        idx = np.flatnonzero(np.asarray(split["partitions"] if grouped else rows.Split) == "test")
        seq = rows.sequence.iloc[idx]
        features = dict(length=seq.str.len().to_numpy(),
                        gc=(seq.str.count("[GC]") / seq.str.len()).to_numpy())
        if grouped:
            y, fits = load_panel(b, root / "fits", idx, rows, split)
            names = ["mrnafm_native", "mrnafm_concat", "mrnafm_cross", "ntv2_native", "esm2_native"]
            output[benchmark] = analyze(y, fits, names, np.asarray(split["groups"])[idx], features, False)
            continue
        y, fits = load_panel(b, SWAPS / "outputs", idx, rows)
        report, = (SWAPS / "local_analyses/paired-report-v1").glob(b + "__*.json")
        comparisons = json.loads(report.read_bytes())["analysis"]["per_seed"]
        singles = [k for k in fits if "/unimodal" in k]
        strongest = max(singles, key=lambda k: fits[k][0][0])
        for swap in ("original", "mrnafm", "rinalmo", "calm", "nt500m", "hyenadna",
                     "esm2_35m", "esm2_150m", "protbert"):
            keys = [k for k in singles if k.startswith(swap + "/")]
            replaced = {k.split(":")[-1] for k in keys}
            keys += [k for k in singles if k.startswith("original/") and k.split(":")[-1] not in replaced]
            # Use one representation per modality so codon averaging does not add a vote.
            keys = [max((k for k in keys if k.endswith(":" + m)), key=lambda k: fits[k][0][0])
                    for m in ("dna", "rna", "prot")]
            ref = max(keys, key=lambda k: fits[k][0][0])
            if swap != "original":
                saved, = [c["second"] for c in comparisons if c["seed"] == 0 and
                          c["first"] == swap + "/concat" and "unimodal" in c["second"]]
                if saved.split("/")[1] != ref.split("/")[1]:
                    historical, = [k for k in keys if k.split("/")[1] == saved.split("/")[1]]
                    output[b + "/" + swap + "/historical"] = analyze(
                        y, fits, [historical, swap + "/concat", swap + "/cross"] +
                        [k for k in keys if k != historical], seq, features, b == "ecoli_proteins")
            names = [ref, swap + "/concat", swap + "/cross"] + [k for k in keys if k != ref]
            output[b + "/" + swap] = analyze(y, fits, names, seq, features, b == "ecoli_proteins")
            if strongest != ref:
                output[b + "/" + swap + "/external"] = analyze(
                    y, fits, [strongest, *names[1:3], *keys], seq, features, b == "ecoli_proteins")
    print("{\n" + ",\n".join(json.dumps(k) + ": " + json.dumps(v, allow_nan=False)
                              for k, v in output.items()) + "\n}")


if __name__ == "__main__":
    main()

