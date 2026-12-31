"""Describe half-life prediction errors without fitting or selecting a router.

Run from the repository root with python -m Code.stage4.half_life_features.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from Code.shared_code.fusion.region_inputs import coding_layout
from Code.stage4.sequence_opportunity import ROOT, load_panel

PANEL = ROOT / "region_aware_half_life_matched/rnahl-human"
SOURCE = Path(".data-cache/mrnabench/rnahl-human.parquet")


def features(row):
    seq = row.sequence.upper().replace("U", "T")
    layout = coding_layout(seq, row.cds, terminal_stop="mask")
    start, end = layout.cds_start, layout.cds_end
    assert set(seq) <= set("ACGT")

    def gc(region):
        return (region.count("G") + region.count("C")) / len(region) if region else np.nan

    return dict(length=len(seq), cds_fraction=(end-start)/len(seq),
                utr3_fraction=(len(seq)-end)/len(seq), utr5_fraction=start/len(seq),
                gc5=gc(seq[:start]), gc_cds=gc(seq[start:end]), gc3utr=gc(seq[end:]),
                gc3=gc(seq[start+2:layout.residue_end:3]))


def read_inputs():
    prep = json.loads((PANEL / "preparation.json").read_bytes())
    cohort = prep["cohort"]
    assert sha256(SOURCE.read_bytes()).hexdigest() == cohort["source"]["sha256"]
    idx = prep["positions"]["test"]
    y, fits = load_panel("rnahl-human", PANEL / "fits", idx, preparation=prep)
    source = pd.read_parquet(SOURCE, columns=["sequence", "cds", "target"])
    ids = [cohort["row_ids"][i] for i in idx]
    positions = [int(key.split(":")[1]) for key in ids]
    assert ids == [f"rnahl-human:{i}" for i in positions] and len(set(ids)) == len(y)
    rows = source.iloc[positions]
    assert np.array_equal(rows.target.to_numpy(np.float32), y)
    groups = np.array(cohort["groups"])[idx]
    assert len(y) == 1933 and len(set(groups)) == 1369
    names = ["rnafm__native__" + k + "__true" for k in
             ("rna_only", "concat_mask", "attention_cds", "concat")]
    names.append("esm2_8m__native__protein_only")
    pred = np.array([[fits[k][s][1] for s in range(3)] for k in names])
    return pd.DataFrame(features(row) for row in rows.itertuples()), groups, y, pred


def contrasts(loss):
    r, c, a, plain, p = loss
    return np.stack([r-c, c-a, r-plain, r-p], axis=-1)


def conditional(x, strata, gains, valid, ids, draws=None):
    """Compare top and bottom feature quartiles within each predictor stratum.

    Average strata equally within seed. Bootstrap whole groups, retaining
    the same boundaries and ranks, with all three seeds paired.
    """
    results, boot = [], []
    for seed, bins in enumerate(strata):
        differences, sampled = [], []
        for label in np.unique(bins[valid]):
            take = np.flatnonzero(valid & (bins == label))
            lo, hi = np.quantile(x[take], [.25, .75])
            assert hi > lo
            high, low = take[x[take] >= hi], take[x[take] <= lo]
            values = gains[seed]
            differences.append(values[high].mean(0) - values[low].mean(0))
            if draws is not None:
                def average(indices):
                    w = draws[:, ids[indices]]
                    assert w.sum(1).min() > 0
                    return (w @ values[indices]) / w.sum(1, keepdims=True)
                sampled.append(average(high) - average(low))
        results.append(np.mean(differences, axis=0))
        if sampled:
            boot.append(np.mean(sampled, axis=0))
    result = dict(mean=np.mean(results, axis=0).tolist(), seeds=np.array(results).tolist())
    if boot:
        result["_draws"] = np.mean(boot, axis=0)
        result["ci"] = np.percentile(np.mean(boot, axis=0), [2.5, 97.5], axis=0).T.tolist()
    return result


def analyze():
    if not __debug__:
        raise RuntimeError("Enable assertions to verify inputs")
    frame, groups, y, pred = read_inputs()
    _, ids = np.unique(groups, return_inverse=True)
    n = ids.max()+1
    draws = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=2000).astype(float)
    ranks = rankdata(pred, axis=-1)
    err = abs(ranks-rankdata(y))*100/len(y)
    gain = contrasts(err)
    mse_gain = contrasts((pred-y)**2)
    spread = abs(ranks[0]-ranks[-1])
    quintiles = (5*(rankdata(spread, axis=1)-1)/len(y)).astype(int)
    joint = 5*((ranks[0]-1)*5//len(y)) + (ranks[-1]-1)*5//len(y)
    out = dict(rows=len(y), groups=int(n), source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
               contrast_order=["C-R", "A-C", "plain-R", "protein-R"],
               rank_gain_mean=gain.mean(axis=(0, 1)).tolist(), features={})
    simulations = []
    out["feature_spearman"] = frame.corr(method="spearman").to_dict()
    for name, column in frame.items():
        x = column.to_numpy()
        ok = np.isfinite(x)
        cuts = np.quantile(x[ok], [.25, .5, .75])
        quartiles = np.searchsorted(cuts, x)
        record = dict(n=int(ok.sum()), cuts=cuts.tolist(),
                      disagreement_rho=[float(spearmanr(x[ok], s[ok]).statistic) for s in spread],
                      quartile_counts=[int((ok & (quartiles == i)).sum()) for i in range(4)],
                      quartile_gains=[gain[:, ok & (quartiles == i)].mean((0, 1)).tolist()
                                      for i in range(4)])
        record["within_disagreement"] = conditional(x, quintiles, gain, ok, ids, draws)
        simulations.append(record["within_disagreement"].pop("_draws")[:, :2])
        record["within_both_predictions"] = conditional(x, joint, gain, ok, ids)
        record["squared_error"] = conditional(x, quintiles, mse_gain, ok, ids)
        out["features"][name] = record
    # Simultaneous bands over the eight features and two main path contrasts.
    samples = np.stack(simulations, axis=1)
    centers = np.array([v["within_disagreement"]["mean"][:2] for v in out["features"].values()])
    se = samples.std(axis=0, ddof=1)
    critical = np.quantile(np.max(abs(samples-centers)/se, axis=(1, 2)), .95)
    for i, record in enumerate(out["features"].values()):
        margin = critical*se[i]
        record["simultaneous_ci"] = np.stack([centers[i]-margin, centers[i]+margin], axis=1).tolist()

    # Check whether UTR size and composition track the same attention contrast.
    for name, other in [("utr3_fraction", "gc3utr"), ("gc3utr", "utr3_fraction")]:
        x, control = frame[name].to_numpy(), frame[other].to_numpy()
        ok = np.isfinite(x) & np.isfinite(control)
        bins = quintiles * 3 + np.searchsorted(np.quantile(control[ok], [1/3, 2/3]), control)
        check = conditional(x, bins, gain, ok, ids, draws)
        check.pop("_draws")
        out["features"][name]["within_disagreement_and_other_utr_feature"] = check
    return out


if __name__ == "__main__":
    print(json.dumps(analyze(), indent=2, allow_nan=False))
