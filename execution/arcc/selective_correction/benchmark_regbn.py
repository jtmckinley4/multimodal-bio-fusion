"""Bounded RegBN timing on training rows only. No fit, evaluation or checkpoint files."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from execution.arcc.selective_correction import run  # noqa: E402

STEPS = 12
GIB = 1024**3


def measure(device, action):
    """Include Python, data access and GPU work. Synchronize both timing boundaries."""
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    value = action()
    if cuda:
        torch.cuda.synchronize(device)
    metrics = {"seconds": time.perf_counter() - start}
    if cuda:
        free, total = torch.cuda.mem_get_info(device)
        metrics.update(peak_allocated_gib=torch.cuda.max_memory_allocated(device) / GIB,
                       peak_reserved_gib=torch.cuda.max_memory_reserved(device) / GIB,
                       free_after_gib=free / GIB, total_gib=total / GIB)
    return value, metrics


def benchmark(trial, arm, emit):
    """Use the coding recipe from Trial.fit, including optimizer state and backprop."""
    cfg, data = trial.cfg, trial.data
    if (not cfg.mina_regbn or arm not in ("R2", "R3")
            or data.task not in ("classification", "regression")):
        raise ValueError("Expected a flattened RegBN coding benchmark")
    train = data.indices["train"]
    if len(train) < STEPS * cfg.batch:
        raise ValueError("Benchmark requires twelve full training batches")
    batches = run.training.batches(train, cfg.batch, cfg.seed)
    model, setup = measure(trial.device, lambda: trial.build(arm))
    emit("build", setup)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=1e-5)

    def update():
        optimizer.zero_grad(set_to_none=True)
        pred, _ = trial.forward(model, ids, "train", 0, step, lr=optimizer.param_groups[0]["lr"])
        y = torch.tensor([data.labels[i] for i in ids], device=trial.device)
        loss = (F.cross_entropy(pred, y.long()) if data.task == "classification"
                else F.mse_loss(pred.flatten(), y.float()))
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite benchmark loss")
        loss.backward()
        optimizer.step()

    times = []
    measurements = [setup]
    for step in range(STEPS):
        ids = next(batches)
        _, metrics = measure(trial.device, update)
        measurements.append(metrics)
        times.append(metrics["seconds"])
        # Inspect the next update's workload outside the timed region.
        active = {m: int(torch.count_nonzero(torch.linalg.vector_norm(
            solver.coeff, ord=float("inf"), dim=1))) for m, solver in model.filters.items()}
        emit("batch", dict(metrics, batch=step + 1, active_rows_after=active,
                           penalty_checks={m: s.penalty_checks[-1] for m, s in model.filters.items()},
                           cumulative_fallbacks={m: s.fallbacks for m, s in model.filters.items()}))

    # Read one training batch with the historical map. Never select on validation or test.
    model.eval()
    with torch.no_grad():
        (scores, _), inference = measure(
            trial.device, lambda: trial.forward(model, ids, "train"))
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite historical projection")
    emit("inference", inference)
    measurements.append(inference)
    # Include the best-weight host copy used by Trial.fit, but never write it to disk.
    snapshot, copy_time = measure(trial.device, lambda: {
        k: v.to("cpu", copy=True) for k, v in model.state_dict().items()})
    host_bytes = sum(v.numel() * v.element_size() for v in snapshot.values())
    del snapshot
    emit("host_copy", dict(copy_time, size_gib=host_bytes / GIB))
    measurements.append(copy_time)
    summary = dict(cold_seconds=times[0], last_four_median_s=statistics.median(times[-4:]),
                   last_four_max_s=max(times[-4:]), train_batches_per_epoch=math.ceil(len(train)/cfg.batch),
                   batches_measured=STEPS, batch_size=cfg.batch)
    if trial.device.type == "cuda":
        for name in ("peak_allocated_gib", "peak_reserved_gib"):
            summary[name] = max(row[name] for row in measurements)
    emit("summary", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("ecoli-rna", "stability"))
    parser.add_argument("arm", choices=("R2", "R3"))
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    job = os.environ.get("SLURM_JOB_ID")
    if not job or not job.isdigit() or torch.cuda.device_count() != 1:
        raise RuntimeError("One allocated GPU required")
    if (ROOT / "workspace.txt").read_text().strip() != "regbn":
        raise RuntimeError("Expected the RegBN workspace")
    from newton_layout import activate, workspace_path
    activate(ROOT)
    log = workspace_path(ROOT, "outputs/logs") / f"benchmark-{job}-{args.case}-{args.arm}.jsonl"
    with ExitStack() as stack:
        stream = stack.enter_context(log.open("x", encoding="utf8"))

        def emit(phase, metrics):
            line = json.dumps(dict(job=job, case=args.case, arm=args.arm, phase=phase,
                                   **metrics), allow_nan=False)
            print(line, file=stream, flush=True)
            print(line, flush=True)

        cfg = run.settings_for(args.case, 0, grid=run.flat_regbn.default_grid(args.case),
                               mina_regbn=True)
        emit("start", dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__),
                           cuda=torch.version.cuda, numpy=np.__version__, settings=asdict(cfg),
                           source=run.source(), manifest=run.inputs.digest(ROOT / "SHA256SUMS"),
                           cache=str(args.cache.resolve())))
        try:
            key, setting, _, _ = run.CASES[args.case]
            start = time.perf_counter()
            data = run.inputs.coding(stack, args.cache, key, setting)
            trial = run.training.Trial(data, cfg, "cuda")
            count = len(data.indices["train"])
            history = run.flat_regbn.history_bytes(trial.widths, cfg.grid, count)
            emit("inputs", dict(seconds=time.perf_counter()-start, train_rows=count,
                                widths=trial.widths, history_gib=history/GIB,
                                inputs=run.fingerprint(data.evidence),
                                cohort=run.fingerprint([data.indices, data.groups, data.labels])))
            if history + cfg.map_limit > torch.cuda.mem_get_info()[0]:
                raise MemoryError("History and tile exceed available GPU memory")
            benchmark(trial, args.arm, emit)
        except Exception as exc:
            emit("failed", dict(reason=str(exc), peak_allocated_gib=torch.cuda.max_memory_allocated()/GIB,
                                peak_reserved_gib=torch.cuda.max_memory_reserved()/GIB))
            raise


if __name__ == "__main__":
    main()
