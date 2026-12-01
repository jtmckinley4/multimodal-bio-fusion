"""Exercise the separate E. coli follow-up report with synthetic fit files."""

import json
from pathlib import Path
from shutil import copytree
import sys

import pandas as pd
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.fusion import ecoli_mrnafm_report, run_identity, swap_plan, swap_reporting


@pytest.fixture
def report_inputs(tmp_path, monkeypatch):
    benchmark = "ecoli_proteins"
    rows = pd.DataFrame({
        "sequence": ["AAA", "AAC", "ACA", "ACC", "CAA", "CAC"],
        "length": [3] * 6,
        "Split": ["train", "val", "test", "test", "test", "test"],
        "Value": [0, 1, 0, 1, 0, 1],
    })
    monkeypatch.setattr(ecoli_mrnafm_report.datasets, "blf_benchmark_rows", lambda key: rows.copy())
    context = swap_reporting.benchmark_context(
        rows, task="classification", label_column="Value", split_column="Split",
    )
    actual_config = {
        "lr": 3e-5, "weight_decay": 1e-5, "batch_size": 32, "max_epochs": 500,
        "early_stopping_patience": 20, "plateau_patience": 5, "entropy_lambda": 0.0,
        "channels": 100, "tconv": "equation", "seed": 0,
    }
    encoders = {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}
    roots = {
        "reference_root": tmp_path / "reference", "ernie_root": tmp_path / "ernie",
        "nucleicbert_root": tmp_path / "nucleicbert",
    }
    sources = [
        ("reference_root", "mrnafm", ("unimodal:rna",)),
        ("ernie_root", "rnaernie", ("mil", "concat")),
        ("ernie_root", "ernierna", ("mil", "concat")),
        ("nucleicbert_root", "nucleicbert", ("mil", "concat")),
    ]
    predictions = {"unimodal:rna": [0, 0, 0, 0], "mil": [0, 1, 0, 0], "concat": [0, 1, 0, 1]}
    for root, encoder, variants in sources:
        for variant in variants:
            for seed in range(3):
                config = {**actual_config, "seed": seed, "entropy_lambda": 0.01 if variant == "mil" else 0.0}
                identity = run_identity.make_identity(
                    benchmark=benchmark, variant=variant, config=config,
                    inputs={**context, "encoders": {**encoders, "rna": encoder}},
                    model={"contract": "synthetic-fit", "n_outputs": 2},
                    loader=run_identity.blf_loader_spec(config, run_identity.MODALITIES),
                )
                path = swap_plan.result_path(roots[root] / benchmark / encoder, benchmark, variant, config)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({
                    "identity": identity, "benchmark": benchmark, "variant": variant,
                    "config": config, "test_truth": [0, 1, 0, 1], "test_prediction": predictions[variant],
                }), encoding="utf-8")
    return tmp_path / "reports", {**roots, "config": actual_config, "mil_lambda": 0.01, "draws": 25}, encoders


def test_report_reads_relocated_fit_bytes_without_resampling(report_inputs, monkeypatch):
    directory, arguments, encoders = report_inputs
    saved, path, computed = ecoli_mrnafm_report.build_report(
        directory, **arguments, original_encoders=encoders,
    )
    assert computed
    assert saved["identity"]["reference_policy"] == "retrospective-highest-observed-three-seed-test-single"
    summaries = saved["analysis"]["seed_summary"]
    assert [row["difference"] for row in summaries] == [25.0, 50.0] * 3
    assert all(row["valid_draws"] == 25 for row in summaries)
    assert len(saved["analysis"]["per_seed"]) == 18

    changed_draws = {**arguments, "draws": 30}
    alternate, alternate_path, alternate_computed = ecoli_mrnafm_report.build_report(
        directory, **changed_draws, original_encoders=encoders,
    )
    assert alternate_computed and alternate_path != path

    def forbidden(*args, **kwargs):
        pytest.fail("Read-only report attempted to calculate bootstrap samples")

    monkeypatch.setattr(swap_reporting, "calculate", forbidden)
    restored = dict(arguments)
    for key in ("reference_root", "ernie_root", "nucleicbert_root"):
        root = arguments[key]
        relocated = root.with_name(root.name + "-moved")
        copytree(root, relocated)
        restored[key] = relocated
    assert ecoli_mrnafm_report.read_report(directory, **restored) == (saved, path)
    assert ecoli_mrnafm_report.read_report(directory, **{**restored, "draws": 30}) == (
        alternate, alternate_path,
    )

    fit = next(restored["reference_root"].rglob("*.json"))
    fit.write_bytes(fit.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="No saved mRNA-FM report matches"):
        ecoli_mrnafm_report.read_report(directory, **restored)


def test_mismatched_recorded_cohort_stops_before_publication(report_inputs):
    directory, arguments, encoders = report_inputs
    path = next(arguments["nucleicbert_root"].rglob("*.json"))
    fit = json.loads(path.read_bytes())
    fit["identity"]["inputs"]["rows"]["sha256"] = "0" * 64
    path.write_text(json.dumps(fit), encoding="utf-8")

    with pytest.raises(ValueError, match="canonical benchmark"):
        ecoli_mrnafm_report.build_report(directory, **arguments, original_encoders=encoders)
    assert not directory.exists()
