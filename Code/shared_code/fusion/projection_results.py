"""Read the Table 49 controls and verify projection-width fits without training."""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import torch

from .. import datasets
from . import blf, controlled_experiment, run_identity, train


def table49(path):
    """Read only the two rounded reference rows in the dated short report."""
    lines = path.read_text(encoding="utf-8").splitlines()
    columns = ("cov_vac_degradation", "fungal_expression", "ecoli_proteins", "mrna_stability")
    rows = {}
    for method, label in (("projected_concat", "projected"), ("normalized_concat", "normalized")):
        line, = [s for s in lines if s.startswith(f"Concatenation, each stream {label} &")]
        values = line.removesuffix(r"\\").replace(r"\textbf{", "").replace("}", "").split("&")[1:]
        # Preserve the reported precision. E. coli is already a percentage here.
        rows[method] = dict(zip(columns, (v.strip() for v in values), strict=True))
    return rows


def load_panel(benchmark, root, reference, seeds, variants):
    """Incomplete panels stay pending. Refuse mismatched rows, training or encoders."""
    folder = root / benchmark
    manifest = folder / "run-inputs.json"
    if not manifest.exists():
        return None
    run = json.loads(manifest.read_bytes())
    if (run["benchmark"] != benchmark or set(run["designs"]) != set(variants) - {"concat"}
            or run["encoders"] != {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}):
        raise ValueError(f"{benchmark}: unexpected projection panel")
    sources = {manifest.name: manifest}
    records = {key: {} for key in variants}
    for seed in seeds:
        for key in variants:
            location = reference / benchmark if key == "concat" else folder
            paths = list(location.glob(f"{benchmark}__{key}__*__seed{seed}.json"))
            if not paths:
                return None
            path, = paths
            fit = train.Result.load(path)
            settings = dict(run["settings"], seed=seed)
            identity = run_identity.validate_identity(
                fit.extra_fields["identity"], config=settings, variant=key, benchmark=benchmark)
            if (fit.config != settings or fit.variant != key or fit.benchmark != benchmark
                    or identity["inputs"]["caches"] != run["caches"]
                    or identity["inputs"]["encoders"] != run["encoders"]):
                raise ValueError(f"{path.name}: incompatible fit")
            sources[path.name] = path
            records[key][seed] = fit

    baseline = records["concat"][seeds[0]].extra_fields["identity"]
    for method, fits in records.items():
        for seed, fit in fits.items():
            # The sampler generator changes with the training seed.
            loader = records["concat"][seed].extra_fields["identity"]["loader"]
            identity = fit.extra_fields["identity"]
            model = identity["model"]
            # Plain concatenation declares its DNA and output widths explicitly.
            kwargs = dict(model["kwargs"])
            if method == "concat":
                if (kwargs.pop("dna_width"), kwargs.pop("out_width")) != (600, 600):
                    raise ValueError("Unexpected concatenation widths")
            if (identity["inputs"] != baseline["inputs"] or identity["loader"] != loader
                    or kwargs != {"channels": 100, "tconv": "equation"}
                    or dict(model, kwargs=baseline["model"]["kwargs"]) != baseline["model"]):
                raise ValueError(f"{benchmark}: incompatible inputs, loader or predictor")
    return run, records, sources


def parameter_counts(run, records):
    """Count model shapes only. No allocation of fitted weights or token caches."""
    from . import fusion_variants  # Register the projection and normalization controls.

    example = next(iter(records["concat"].values())).extra_fields["identity"]["model"]
    streams = SimpleNamespace(widths=example["widths"], n_outputs=example["n_outputs"], resolutions=None)
    counts = {}
    with torch.device("meta"):
        for key in (*records, "projected_concat", "normalized_concat"):
            model = blf.build(streams, key, channels=100, tconv="equation")
            counts[key] = sum(p.numel() for p in model.parameters() if p.requires_grad)
            if key in run["designs"]:
                info = run["projection_models"][key]
                if (info["stream_width"] != fusion_variants.PROJECTION_WIDTHS[key]
                        or info["joined_width"] != model.fusion.fuse.in_features
                        or info["output_width"] != 600 or info["trainable_parameters"] != counts[key]):
                    raise ValueError(f"{key}: parameter count or projection shape changed")
    return counts


def comparison(benchmark, panel, data_root, report_path, seeds, contrasts, draws, bootstrap_seed,
               *, recompute=False):
    """Read a source-bound report by default. Recalculation never writes files."""
    run, records, sources = panel
    spec = datasets.DATASETS[benchmark]
    csv = data_root / spec.path
    # Git may change line endings on checkout. Bind the report to normalized text.
    fingerprints = {name: hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                    for name, path in {**sources, csv.name: csv}.items()}
    contract = dict(benchmark=benchmark, seeds=list(seeds), draws=draws, bootstrap_seed=bootstrap_seed,
                    contrasts=[list(pair) for pair in contrasts], sources=fingerprints)
    if not recompute:
        if not report_path.is_file():
            return None
        report = json.loads(report_path.read_bytes())
        if report["contract"] != contract:
            raise ValueError(f"{benchmark}: saved projection report inputs or settings changed")
        return report

    rows = datasets.blf_benchmark_rows(benchmark, data_dir=data_root)
    intervals = controlled_experiment.paired_intervals(
        records, rows=rows, split_column=spec.split_column, task=spec.task, groups=rows.sequence,
        seeds=seeds, comparisons=[(f"{a} - {b}", a, b) for a, b in contrasts],
        draws=draws, bootstrap_seed=bootstrap_seed)
    test = rows[rows[spec.split_column] == "test"]
    truth = test["Value"].to_numpy(dtype=np.int64 if spec.task == "classification" else np.float32)
    scores = {key: [float(train.score_rows(spec.task, truth, np.asarray(fits[s].test_prediction)))
                    for s in seeds] for key, fits in records.items()}
    return dict(contract=contract, scores=scores, parameters=parameter_counts(run, records),
                intervals=intervals)
