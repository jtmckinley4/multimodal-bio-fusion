"""Paired, three-seed ERNIE-RNA comparisons on the four supplied test splits."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Code"))
from shared_code import datasets
from shared_code.fusion import run_identity, swap_reporting, train
from shared_code.fusion.residual_gates.results import sequence_groups

RESULTS = ROOT / "Code/stage4/results"
H100 = RESULTS / "newton_h100_seeds012/outputs"
SEEDS = (0, 1, 2)
DRAWS = 2000


def compare(key, *, cross_only=False):
    rows = datasets.blf_benchmark_rows(key)
    task = datasets.DATASETS[key].task
    context = swap_reporting.benchmark_context(rows, task=task, label_column="Value", split_column="Split")
    y = rows.loc[rows.Split == "test", "Value"].to_numpy(dtype=np.int64 if task == "classification" else np.float32)
    groups, unseen, audit = sequence_groups(rows, "test", context)
    if key == "ecoli_proteins":
        base = RESULTS / "newton_ecoli_ernie/outputs"
        fusion = base / "ecoli_ernie/phaseB"
        single = base / "ecoli_ernie_singles/phaseB"
    else:
        single = fusion = RESULTS / "newton_rna_encoder_swaps/outputs/rna_encoder_swaps/phaseB"
    models = {
        "ernierna": (single / key / "ernierna", "unimodal:rna", "ernierna"),
        "mil": (fusion / key / "ernierna", "mil", "ernierna"),
        "concat": (fusion / key / "ernierna", "concat", "ernierna"),
        "rnafm": (H100 / "phaseA" / key, "unimodal:rna", "rnafm"),
        "mrnafm": (H100 / "phaseB" / key / "mrnafm", "unimodal:rna", "mrnafm"),
    }
    if cross_only:
        models = {
            "ernierna": models["ernierna"],
            "cross": (RESULTS / "ernie-cross" / key / "ernierna", "cross", "ernierna"),
        }
    predictions, sources, scores = {}, {}, {}
    rna_cache = None
    for name, (folder, variant, encoder) in models.items():
        predictions[name], scores[name] = [], []
        for seed in SEEDS:
            config = train.TrainConfig(seed=seed, tconv="equation", entropy_lambda=.01 if name == "mil" else 0.)
            path = folder / (f"{key}__{variant.replace(':', '-')}__lambda{config.entropy_lambda}"
                             f"__ch100__equation__seed{seed}.json")
            raw = path.read_bytes()
            d = json.loads(raw)
            inputs = run_identity.validate_identity(d["identity"], config=asdict(config),
                                                    benchmark=key, variant=variant)["inputs"]
            if (d["benchmark"] != key or d["variant"] != variant or d["config"] != asdict(config)
                    or any(inputs[k] != v for k, v in context.items()) or inputs["encoders"]["rna"] != encoder
                    or not np.array_equal(y, d["test_truth"])):
                raise ValueError(f"Unmatched inputs: {path}")
            if encoder == "ernierna":
                rna_cache = rna_cache or inputs["caches"]["rna"]
                if inputs["caches"]["rna"] != rna_cache or (name != "ernierna" and inputs["encoders"] !=
                        {"dna": "ntv2_100m", "rna": encoder, "prot": "esm2_8m"}):
                    raise ValueError(f"Unmatched streams: {path}")
            p = np.asarray(d["test_prediction"])
            if p.shape != y.shape or not np.isfinite(p).all() or (
                    task == "classification" and not np.isin(p, [0, 1, 2]).all()):
                raise ValueError(f"Invalid predictions: {path}")
            score = train.score_rows(task, y, p)
            if not np.isclose(score, d["test_score"], atol=1e-10, rtol=0):
                raise ValueError(f"Score mismatch: {path}")
            sources[path.relative_to(ROOT).as_posix()] = hashlib.sha256(raw).hexdigest()
            predictions[name].append(p)
            scores[name].append(score)

    pairs = [("mil", "ernierna"), ("concat", "ernierna"), ("concat", "mil"),
             ("ernierna", "rnafm"), ("ernierna", "mrnafm"), ("concat", "mrnafm"), ("mil", "mrnafm")]
    if cross_only:
        pairs = [("cross", "ernierna")]

    def intervals(indices=None):
        return train.seed_averaged_bootstrap(
            task, y, predictions, [(f"{a} - {b}", a, b) for a, b in pairs],
            groups=groups, rows=indices, draws=DRAWS, seed=0, require_finite=True)

    report = dict(task=task, sources=sources, scores=scores, audit=audit, full=intervals())
    if len(unseen) != len(y):
        report["unseen_in_train_and_validation"] = intervals(unseen)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cross-only", action="store_true", help="Compare cross-attention with ERNIE-RNA alone.")
    args = parser.parse_args()
    target = RESULTS / "newton_rna_encoder_swaps/local_analyses/ernierna-paired-20261230.json"
    if args.cross_only:
        target = RESULTS / "ernie-cross/local_analyses/ernierna-cross-paired-20261231.json"
    if target.exists():
        raise FileExistsError(target)
    report = dict(seeds=SEEDS, draws=DRAWS, bootstrap_seed=0, interval="paired 95% percentile by sequence",
                  producer=run_identity.producer_record(repository=ROOT),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), benchmarks={})
    for benchmark in datasets.BLF_BENCHMARKS:
        report["benchmarks"][benchmark] = compare(benchmark, cross_only=args.cross_only)
        print(benchmark, report["benchmarks"][benchmark]["audit"], flush=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    target.parent.mkdir(exist_ok=True, parents=True)
    with target.open("x", encoding="utf8") as out:
        out.write(payload + "\n")
