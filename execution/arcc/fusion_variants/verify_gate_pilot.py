"""Check the six E. coli pilot fits before releasing the other eleven seed jobs."""

import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys


PILOT = "ecoli_proteins"
GATES = ("masked_concat", "gelu", "mgelu", "context_mgelu", "spline", "centered_mgelu")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_runtime(seconds):
    # Reserve 30 minutes per pilot fit. Sixfold row growth and 50% extra
    # time for the largest benchmark put a 150-minute panel at 22.5 hours.
    require(len(seconds) == 6 and all(0 < s <= 5400 for s in seconds), "Invalid or >90 min fit")
    require(sum(seconds) <= 9000, "Pilot exceeds 150 minutes of allocated runtime")


def accounting(ids):
    report = subprocess.check_output(
        ["sacct", "-X", "-n", "-P", "-j", ",".join(ids),
         "-o", "JobID,State,ExitCode,ElapsedRaw"], text=True)
    times = {}
    for line in report.splitlines():
        job, state, code, elapsed = line.split("|")
        require(job not in times and state == "COMPLETED" and code == "0:0", line)
        times[job] = int(elapsed)
    require(set(times) == set(ids), "Incomplete Slurm accounting")
    return times


def check_output(path, data, labels, elapsed):
    history = data["history"]
    require(0 < len(history) == data["epochs"] <= data["config"]["max_epochs"], "Epoch count")
    for i, row in enumerate(history):
        require(row["epoch"] == i and math.isfinite(row["train_loss"])
                and 0 <= row["val_score"] <= 1, "Invalid training history")
    best = max(history, key=lambda row: row["val_score"])
    require(best["epoch"] == data["best_epoch"] and best["val_score"] == data["val_score"],
            "Selected epoch mismatch")
    val = data["validation"]
    require(0 < data["seconds"] <= elapsed + 2, "Fit time disagrees with Slurm")
    require(0 < val["peak_fit_gpu_bytes_this_session"] <= 70 * 1024**3, "Invalid or >70 GiB peak")
    for split, truth, predictions in (
        ("val", val["truth"], val["prediction"]),
        ("test", data["test_truth"], data["test_prediction"]),
    ):
        require(truth == labels[split] and len(predictions) == len(truth) > 0,
                f"{split} labels or count mismatch")
        require(all(type(p) is int and p in (0, 1, 2) for p in predictions), "Invalid class")
        accuracy = sum(p == t for p, t in zip(predictions, truth)) / len(truth)
        require(math.isclose(accuracy, data[split + "_score"], abs_tol=1e-10),
                f"{split} accuracy mismatch")
    artifact = data["model_artifact"]
    weights = path.with_suffix(".weights.pt")
    require(weights.name == artifact["file"] and weights.stat().st_size == artifact["size_bytes"] > 0
            and digest(weights) == artifact["sha256"], "Weight mismatch")


def verify(root, results, snapshot):
    require(digest(root / "source-snapshot.json") == snapshot, "Pilot package changed")
    sys.path[:0] = [str(root), str(root / "Code")]
    import run_fusion_variants as launcher
    launcher.verify_package(root)
    from shared_code.datasets import blf_benchmark_rows
    from shared_code.fusion import run_identity, train
    from shared_code.fusion.residual_gates.panel import DESIGNS

    with (results / "logs/ecoli-seed0-jobs.tsv").open() as stream:
        jobs = list(csv.DictReader(stream, delimiter="\t"))
    require([j["name"] for j in jobs] == ["check", *GATES], "Unexpected pilot schedule")
    ids = [j["job_id"] for j in jobs]
    require(len(set(ids)) == 7 and all(i.isdigit() for i in ids), "Invalid job IDs")
    times = accounting(ids)
    print("Slurm seconds including input checks", times, flush=True)
    check_runtime([times[i] for i in ids[1:]])
    folder = results / PILOT
    record = folder / "run-inputs.json"
    evidence = json.loads(record.read_bytes())
    config = asdict(train.TrainConfig(**launcher.SETTINGS, seed=0))
    require(evidence["source_snapshot_sha256"] == snapshot and evidence["benchmark"] == PILOT
            and evidence["dataset_sha256"] == digest(root / launcher.BENCHMARKS[PILOT])
            and evidence["settings"] == {k: v for k, v in config.items() if k != "seed"}
            and evidence["designs"] == list(DESIGNS.values()), "Pilot inputs mismatch")
    rows = blf_benchmark_rows(PILOT, data_dir=root / "datasets")
    labels = {s: rows.loc[rows.Split == s, "Value"].tolist() for s in ("val", "test")}
    for gate, job in zip(GATES, ids[1:]):
        design = DESIGNS[gate]
        path, = folder.glob(f"{PILOT}__{design}__*__seed0.json")
        data = json.loads(path.read_bytes())
        execution = data["producer"]["variant_execution"]
        require(data["variant"] == design and data["benchmark"] == PILOT and data["config"] == config
                and execution["slurm_job_id"] == job and execution["run_inputs_sha256"] == digest(record)
                and execution["gpu"] == evidence["gpu"] == launcher.EXPECTED_GPU, f"{gate} provenance")
        run_identity.validate_identity(data["identity"], config=config, variant=design, benchmark=PILOT)
        check_output(path, data, labels, times[job])
        print(gate, "verified", data["seconds"], "s", data["validation"]["peak_fit_gpu_bytes_this_session"],
              "peak allocated bytes", flush=True)
    print("PASS: six complete pilot fits. No predictive threshold used.")


if __name__ == "__main__":
    verify(Path.cwd(), Path(sys.argv[1]), sys.argv[2])
