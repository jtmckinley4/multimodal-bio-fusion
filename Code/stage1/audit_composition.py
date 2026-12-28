"""Verify Stage 1 composition controls from cached embeddings, without encoder inference."""
import hashlib
import json
import platform
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import qr
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from shared_code import analysis, datasets, embeddings, encoders, sequences, splits


ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs/figures"
# The live figure bundles now contain the corrected values.
HISTORICAL = FIG / "composition-audit-20261228/historical"
SOURCE = ROOT / "docs/manuscript/figure-sources"


def audit(name, hashes):
    stability = name == "stability"
    prefix = "stab" if stability else name
    snapshot = FIG / name / "results.json"
    previous = HISTORICAL / name / "pair_metrics_all.csv"
    geometry = SOURCE / f"{prefix}_geom.csv"
    shares = SOURCE / f"{prefix}_share.csv"
    diagnostic = FIG / "composition-design-diagnostics.json"
    hashes.update([snapshot, previous, geometry, shares, diagnostic])
    saved = json.loads(snapshot.read_text(encoding="utf8"))
    keys = saved["encoder_keys"]
    seed = saved["seed"]
    if stability:
        data = datasets.load_dataset("mrna_stability", n_rows=1000, seed=seed)
        groups = data.sequences
        cache = "mrna_stability_n1000_seed42"
        features = np.array([sequences.composition_features(s) for s in groups])
        pca_path = HISTORICAL / name / "03_pca_variance_composition_probe.csv"
        hashes.add(pca_path)
        bands = pd.read_csv(pca_path, index_col="encoder")
    else:
        spec = datasets.DATASETS["gtex_pilot"]
        rows = datasets.sample_rows(spec.key)
        data = datasets.retain(spec, rows[rows[spec.split_column] == "train"])
        groups = data.groups
        cache = "gtex_pilot_train"
        regions = ("dna", "transcript", "cds", "utr5", "utr3")
        features = np.array([sequences.transcript_composition_features(*row)
                             for row in zip(*(data.column(k) for k in regions))])
    hashes.add(ROOT / "datasets" / data.spec.path)
    expected = json.loads(diagnostic.read_text())["datasets"][name]
    if hashlib.sha256(features.tobytes()).hexdigest() != expected["composition_float64_bytes_sha256"]:
        raise ValueError(f"{name}: composition matrix differs from the archived input")
    train, test = splits.grouped_holdout_split(groups, seed=seed)
    for idx, part in [(train, "train"), (test, "test")]:
        np.testing.assert_array_equal(idx, saved[("" if stability else "cca_") + part + "_idx"])

    # Independently check the fitted subspace against pivoted QR and the archived rank.
    design = np.column_stack([np.ones(len(groups)), StandardScaler().fit_transform(features)])
    q, r, _ = qr(design, mode="economic", pivoting=True)
    rank = int(np.linalg.matrix_rank(r))
    if rank != expected["default_rank"]:
        raise ValueError(f"{name}: unexpected rank {rank}")
    q = q[:, :rank]
    directory = ROOT / "Code/stage1/embeddings" / cache
    table = saved["retained_tables"]["41" if stability else "23"]
    old = dict(zip(table["index"], table["data"]))
    reference = pd.read_csv(shares, index_col=0).iloc[:, 0]
    residuals, summary = {}, []
    for key in keys:
        encoder = encoders.ENCODERS[key]
        hashes.add(directory / f"{key}.npz")
        x = embeddings.read_saved(encoder, data.inputs_for(encoder), directory, prepared=True)
        y = residuals[key] = analysis.residualize(x, features)
        np.testing.assert_allclose(y, x - q @ (q.T @ x), atol=1e-9, rtol=1e-9)
        with threadpool_limits(limits=8, user_api="blas"):
            np.testing.assert_allclose(analysis.residualize(x, features), y, atol=1e-9, rtol=1e-9)
        label = saved["labels"][key]
        row = dict(dataset=name, encoder=key, local_whole=old[label][1],
                   manuscript_whole=reference[key], whole=analysis.composition_share(x, y))
        if stability:
            top, rest, variance = analysis.pca_bands(x, k=saved["pca_top_k"])
            row.update(local_top_variance=bands.loc[label, "variance share, top 10"],
                       top_variance=variance)
            for part, scores in [("top", top), ("rest", rest)]:
                adjusted = analysis.residualize(scores, features)
                np.testing.assert_allclose(adjusted, scores - q @ (q.T @ scores), atol=1e-9, rtol=1e-9)
                row["local_" + part] = bands.loc[label, "composition share, " + part]
                row[part] = analysis.composition_share(scores, adjusted)
        summary.append(row)
    print(name, "verified caches, split and projection", len(groups), rank, flush=True)
    pairs = []
    historical = pd.read_csv(geometry, index_col=0)
    for item in pd.read_csv(previous).to_dict("records"):
        a, b = item["a"], item["b"]
        pair = a + "|" + b
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            result = analysis.cca_retrieval(residuals[a], residuals[b], train, test, seed)
        pairs.append(dict(dataset=name, pair=pair, queries=len(test),
                          local_cka=item["Linear CKA after control"],
                          manuscript_cka=historical.loc[pair, "CKA_after"],
                          cka=analysis.linear_cka(residuals[a], residuals[b]),
                          local_recall=item["Recall@1 after control"],
                          manuscript_recall=historical.loc[pair, "R1_after"],
                          recall=result["recall"][1],
                          cca_warnings=sum(issubclass(w.category, ConvergenceWarning) for w in caught)))
    return summary, pairs


if __name__ == "__main__":
    start = datetime.now(timezone.utc)
    destination = Path(sys.argv[1])
    files = {Path(__file__).resolve(), *(Path(module.__file__).resolve() for module in
             (analysis, datasets, embeddings, encoders, sequences, splits))}
    with threadpool_limits(limits=1):
        records = [audit(name, files) for name in ("stability", "gtex")]
    destination.mkdir(exist_ok=False)
    for filename, tables in zip(("composition.csv", "pairs.csv"), zip(*records)):
        pd.DataFrame([row for table in tables for row in table]).to_csv(
            destination / filename, index=False, lineterminator="\n")
    manifest = dict(start=start.isoformat(), end=datetime.now(timezone.utc).isoformat(),
                    python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, pandas=pd.__version__, platform=platform.platform(),
                    input_sha256={p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(files)},
                    output_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in sorted(destination.glob("*.csv"))})
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
