"""Computational checks only. No test access or minimum predictive score."""
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch

from shared_code.fusion.selective import inputs, training

ARMS = ("R0", "R1", "R2", "R3")
LIMIT = 7 * 86400


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(meta, arm, identity, data, capacity):
    """Recheck the saved evidence against the currently verified cohort."""
    cfg = identity["settings"]
    require(meta["identity"] == identity and meta["arm"] == arm and meta["split"] == "val",
            "Incompatible RegBN fit")
    result = meta["result"]
    ids = data.indices["val"]
    labels = [data.labels[i] for i in ids]
    require(result["rows"] == ids and result["truth"] == labels
            and result["groups"] == [data.groups[i] for i in ids], "Validation rows changed")
    p = np.asarray(result["predictions"])
    shapes = {(len(ids), data.outputs)}
    if data.outputs == 1:
        shapes.add((len(ids),))
    require(p.shape in shapes and np.isfinite(p).all(), "Invalid validation predictions")
    score = training.score(data.task, labels, p)
    history = meta["history"]
    best = meta["best_epoch"]
    require(0 < len(history) <= cfg["epochs"] and 0 <= best < len(history)
            and (len(history) == cfg["epochs"] or len(history) - 1 - best == cfg["patience"]),
            "Incomplete training history")
    require(best == max(range(len(history)), key=lambda i: history[i]["validation"])
            and math.isfinite(score) and math.isclose(score, result["score"], abs_tol=1e-7)
            and math.isclose(score, history[best]["validation"], abs_tol=1e-6),
            "Validation score disagrees with saved predictions or selected epoch")
    batches = math.ceil(len(data.indices["train"]) / cfg["batch"])
    streams = {"D", "P"} if arm in ("R2", "R3") else set()
    seconds = 0.
    for i, row in enumerate(history):
        require(row["epoch"] == i and math.isfinite(row["loss"]) and math.isfinite(row["validation"]),
                "Invalid epoch or nonfinite training history")
        require(0 < row["peak_allocated"] <= capacity * .9, "Insufficient GPU memory margin")
        for field in ("training_seconds", "validation_seconds"):
            require(math.isfinite(row[field]) and row[field] >= 0, "Invalid timing")
            seconds += row[field]
        checks = row.get("regbn_penalty_checks", {})
        require(set(checks) == streams and row["regbn_fallbacks"] == dict.fromkeys(streams, 0),
                "Missing projections or penalty fallback")
        for records in checks.values():
            require(len(records) == batches, "Missing per-batch penalty checks")
            for c in records:
                require(c["status"] == "verified" and math.isfinite(c["penalty"])
                        and c["penalty"] > 0 and abs(c["projection_norm"] - 1) <= 1e-5
                        and math.isclose(c["penalty"], c["reference_penalty"],
                                         rel_tol=1e-5, abs_tol=1e-8), "Unverified projection")
    require(seconds > 0, "Missing training time")
    return seconds


def panel(folder, identity, data, capacity):
    evidence = {}
    seconds = 0.
    for arm in ARMS:
        path = folder / (arm + ".json")
        meta = json.loads(path.read_text())
        seconds += verify(meta, arm, identity, data, capacity)
        require(inputs.digest(folder / (arm + ".pt")) == meta["weights_sha256"],
                "Weights checksum differs for " + arm)
        evidence[arm] = inputs.digest(path)
    return evidence, seconds


def permit_children(receipt, evidence, seconds):
    require(receipt["files"] == evidence and receipt["checks"] == inputs.digest(Path(__file__)),
            "Seed 0 evidence or checks changed")
    # Leave 10% for variation across seeds. This cannot guarantee the same epoch count.
    require(0 < receipt["wall_seconds"] <= .9 * LIMIT and seconds <= .9 * LIMIT,
            "Seed 0 exceeded the runtime budget for automatic follow-ups")


def fit_panel(trial, folder, identity, run):
    import fcntl

    start = time.monotonic()
    capacity = torch.cuda.get_device_properties(trial.device).total_memory
    seed = trial.cfg.seed
    folder.mkdir(parents=True, exist_ok=True)
    if seed:
        parent = folder.parent / "seed0"
        expected = dict(identity, settings=dict(identity["settings"], seed=0))
        receipt = json.loads((parent / "checks.json").read_text())
        permit_children(receipt, *panel(parent, expected, trial.data, capacity))

    for arm in ARMS:
        with (folder / (arm + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fit_arm(trial, folder, arm, identity, run, capacity)
    evidence, compute = panel(folder, identity, trial.data, capacity)
    receipt = dict(files=evidence, checks=inputs.digest(Path(__file__)),
                   job=os.environ.get("SLURM_JOB_ID"), wall_seconds=time.monotonic() - start,
                   compute_seconds=compute, gpu_bytes=capacity)
    path = folder / "checks.json"
    if path.exists():
        receipt = json.loads(path.read_text())
    if seed == 0:
        permit_children(receipt, evidence, compute)
    tmp = folder / ".checks.tmp"
    tmp.write_text(json.dumps(receipt, allow_nan=False))
    os.replace(tmp, path)
    print("RegBN checks passed", receipt, flush=True)


def fit_arm(trial, folder, arm, identity, run, capacity):
    # The shared runner saves epoch state atomically. Keep uncommitted final files
    # private so interruption during torch.save cannot masquerade as a finished fit.
    work = folder / (".working-" + arm)
    record, weights = (folder / (arm + ext) for ext in (".json", ".pt"))
    if record.exists():
        meta = json.loads(record.read_text())
        verify(meta, arm, identity, trial.data, capacity)
        require(inputs.digest(weights) == meta["weights_sha256"], "Incompatible saved weights")
        print("Reusing verified", arm, flush=True)
        return
    work.mkdir(exist_ok=True)
    staged = work / weights.name
    checkpoint = work / (arm + ".checkpoint.pt")
    if weights.exists():
        require(not staged.exists() and (work / record.name).is_file(),
                "Unrecognized existing weights")
    else:
        for path in (staged, work / record.name):
            if path.exists():
                require(checkpoint.is_file(), "Partial output without recovery checkpoint")
                path.unlink()
        run(trial, work, arm, identity, "fit", resume=True)
    meta = json.loads((work / record.name).read_text())
    verify(meta, arm, identity, trial.data, capacity)
    require(inputs.digest(weights if weights.exists() else staged) == meta["weights_sha256"],
            "Incomplete staged weights")
    if not weights.exists():
        staged.rename(weights)
    (work / record.name).rename(record)
    # Only drop redundant private state after both final files are published.
    for path in (checkpoint, staged, work / record.name):
        path.unlink(missing_ok=True)
    if not any(work.iterdir()):
        work.rmdir()
