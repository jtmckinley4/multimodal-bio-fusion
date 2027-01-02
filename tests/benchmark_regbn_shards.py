"""Read-only R2 checkpoint replay. No training, optimizer, or checkpoint writer."""

import json
import os
import statistics
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from execution.arcc.selective_correction import run
from probe_regbn_distributed import IncrementalShard, compare, weight

SIGNATURE = "ddf4e69e9e2a97e11e2299f58ed1870512ccdb891a5de76e69d0aac126773be2"
IDENTITY = "c63fede41bd8c6c3f09dee649f72fd8c60c89a8fa821eeb05a25cdc524486cd1"
WIDTHS = {"D": 512, "R": 1280, "P": 320}
TARGETS = ("D", "P")
TILE = 4096


def emit(phase, **fields):
    if dist.get_rank() == 0:
        print(json.dumps(dict(phase=phase, **fields), allow_nan=False), flush=True)


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


@contextmanager
def prepare_collective(phase, device="cuda"):
    """All ranks signal readiness before a peer can block on missing data."""
    # Allocate before preparation so a failed allocation inside can be reported.
    failed = torch.zeros((), dtype=torch.int32, device=device)
    try:
        yield
    except Exception:
        failed.fill_(1)
        print(f"Rank {dist.get_rank()} failed during {phase}", flush=True)
        raise
    finally:
        dist.all_reduce(failed, op=dist.ReduceOp.MAX)
    check(not failed.item(), f"Another rank failed during {phase}")


def verify_inputs(stack):
    check(Path(run.__file__).parents[3] == run.ROOT,
          "Import RegBN from the physical ARCC_PROJECT_ROOT")
    cfg = run.settings_for("stability", 0, grid=run.flat_regbn.default_grid("stability"),
                           mina_regbn=True, regbn_update="github")
    data = run.inputs.coding(stack, Path(os.environ["ARCC_CACHE_ROOT"]),
                             "mrna_stability", "mrnafm")
    trial = run.training.Trial(data, cfg, "cuda")
    identity = dict(case="stability", settings=asdict(cfg), task=data.task,
                    outputs=data.outputs, widths=trial.widths, source=run.source(),
                    inputs=data.evidence, cohort=run.fingerprint([data.indices, data.groups, data.labels]),
                    annotations=None, numpy=np.__version__, torch=str(torch.__version__),
                    regbn_revision="mina-v10-section9", update_revision=run.redundancy.REVISION)
    check(run.fingerprint(identity) == IDENTITY, "Source, environment or cohort changed")
    check(trial.widths == WIDTHS and len(data.indices["train"]) == 16940, "Bad cohort")
    emit("inputs", identity=IDENTITY, training_rows=16940)
    return data


def broadcast(value, shape, dtype=torch.float32):
    buf = value.contiguous() if value is not None else torch.empty(shape, device="cuda", dtype=dtype)
    check(tuple(buf.shape) == shape and buf.dtype == dtype, "Broadcast shape or dtype mismatch")
    dist.broadcast(buf, 0)
    return buf


def restore_basis(data):
    # Only rank zero reads the caches. Preserve conditioning_basis training order,
    # fixed grid and GPU normalization, staging 32 rows at a time on every rank.
    basis = torch.empty(16940, 333 * WIDTHS["R"])
    for i in range(0, len(basis), 32):
        x = None
        with prepare_collective(f"basis rows starting at {i}"):
            if data is not None:
                rows = [data.row(j) for j in data.indices["train"][i:i + 32]]
                x = run.flat_regbn.normalized(run.redundancy.fixed_grid(rows, "R", 333).cuda())
        basis[i:i + 32].copy_(broadcast(x, tuple(basis[i:i + 32].shape)))
    return basis


def reference_change(shard, basis, g, b):
    """Recompute the original full factored MAE once, separately from the cache."""
    coeff = shard.coeff.cuda()
    b = b[:, shard.cols]
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    for i in range(0, basis.size(1), TILE):
        x = basis[:, i:i + TILE].cuda()
        for j in range(0, b.size(1), TILE):
            diff = g[:, i:i + TILE].T @ b[:, j:j + TILE]
            diff.addmm_(x.T, coeff[:, j:j + TILE], alpha=-1)
            total += diff.abs_().sum(dtype=torch.float64)
    dist.all_reduce(total)
    return total / shard.entries


def verify_map(shard, basis):
    # Direct products at the corners and center of every tile, including
    # partial tiles and the CPU/GPU boundary. Flush any pending update.
    errors = torch.zeros(2, device=basis.device)
    for r, c, x in shard._advance():
        i = [0, x.size(0) // 2, x.size(0) - 1]
        j = [0, x.size(1) // 2, x.size(1) - 1]
        expected = basis[:, r][:, i].double().T @ shard.coeff[:, c][:, j].double()
        actual = x[i, :][:, j].cpu().double()
        errors[0] = torch.maximum(errors[0], (actual - expected).abs().max())
        errors[1] = torch.maximum(errors[1], expected.abs().max())
    ratio = (errors[0] / errors[1].clamp_min(1e-30)).cuda()
    dist.all_reduce(ratio, op=dist.ReduceOp.MAX)
    check(ratio.item() < 5e-5, f"Map discrepancy {ratio.item()}")
    return ratio.item()


def batch_inputs(data, basis, positions, history):
    ids = broadcast(positions.cuda() if data is not None else None, (len(positions),), torch.long)
    g = basis[ids.cpu()].cuda()
    factors = {}
    with prepare_collective("batch factors"):
        if data is not None:
            rows = [data.row(data.indices["train"][i]) for i in positions.tolist()]
            for m in TARGETS:
                f = run.redundancy.fixed_grid(rows, m, 333).cuda()
                diagnostics = {}
                b, penalty, fallback = run.flat_regbn.solve(
                    g, run.flat_regbn.normalized(f), history[m], diagnostics=diagnostics)
                check(not fallback and diagnostics["status"] == "verified", str(diagnostics))
                history[m].append(penalty)
                factors[m] = b
    for m in TARGETS:
        factors[m] = broadcast(factors.get(m), (len(ids), 333 * WIDTHS[m]))
    return ids, g, factors


def benchmark(stack, world):
    resident = 0.5 if world == 4 else 1.
    for dtype in (torch.float64, torch.float32):
        compare(dtype, "cuda", resident, dist.group.WORLD)
    emit("fixture_pass", workers=world, resident=resident, torch=str(torch.__version__),
         gpu=torch.cuda.get_device_name(), job=os.environ["SLURM_JOB_ID"])
    with prepare_collective("checkpoint and input verification"):
        state = torch.load(os.environ["CHECKPOINT"], map_location="cpu", weights_only=True, mmap=True)
        check(state["signature"] == SIGNATURE and len(state["history"]) == 3, "Unexpected checkpoint")
        data = verify_inputs(stack) if dist.get_rank() == 0 else None
    basis = restore_basis(data)
    shards = {}
    for m in TARGETS:
        prefix = f"filters.{m}."
        coeff = state["model"][prefix + "coeff"]
        check(coeff.shape == (16940, 333 * WIDTHS[m]) and coeff.dtype == torch.float32
              and state["model"][prefix + "updates"].item() == len(state["solver"][m]) == 1590,
              f"Unexpected {m} history")
        shards[m] = IncrementalShard(basis, coeff, state["model"][prefix + "moments"],
                                     "cuda", tile=TILE, resident=resident, group=dist.group.WORLD)
        emit("reconstructed", stream=m, relative_error=verify_map(shards[m], basis))

    # Replay epoch four's first nine batches, then exercise its short batch
    # separately. The latter is a shape check, not a resumed training trajectory.
    batches = list(run.training.batches(list(range(len(basis))), 32, 3))
    check(len(batches) == 530 and len(batches[-1]) == 12, "Unexpected batching")
    times = []
    for step, pos in enumerate(batches[:9] + [batches[-1]]):
        ids, g, factors = batch_inputs(data, basis, torch.as_tensor(pos), state["solver"])
        if step == 0:
            expected = {m: reference_change(shards[m], basis, g, factors[m]) for m in TARGETS}
        torch.cuda.synchronize()
        dist.barrier()
        start = time.perf_counter()
        results = {m: shards[m].update(g, factors[m], ids, 3) for m in TARGETS}
        torch.cuda.synchronize()
        elapsed = torch.tensor(time.perf_counter() - start, device="cuda")
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        if step == 0:
            for m, (change, a) in results.items():
                torch.testing.assert_close(change, expected[m], rtol=5e-5, atol=0)
                moments = state["model"][f"filters.{m}.moments"].clone()
                delta = expected[m].cpu()
                moments[0].mul_(0.9).add_(delta, alpha=0.1)
                moments[1].mul_(0.99).add_(delta.square(), alpha=0.01)
                torch.testing.assert_close(a, weight(moments, 3), rtol=5e-5, atol=0)
                emit("full_mae_pass", stream=m, reference=delta.item(), observed=change.item(), weight=a)
        elif len(ids) == 32:
            times.append(elapsed.item())
        emit("projection", step=step, rows=len(ids), seconds=elapsed.item())
    for m in TARGETS:
        emit("updated_map", stream=m, relative_error=verify_map(shards[m], basis))
    peaks = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved()],
                         device="cuda", dtype=torch.float64) / 2**30
    dist.all_reduce(peaks, op=dist.ReduceOp.MAX)
    emit("pass", workers=world, median_projection_seconds=statistics.median(times),
         max_projection_seconds=max(times), peak_allocated_gib=peaks[0].item(),
         peak_reserved_gib=peaks[1].item(), timed_updates=len(times))


if __name__ == "__main__":
    count = int(os.environ["WORLD_SIZE"])
    check(count in (4, 8) and count == torch.cuda.device_count(), "Wrong allocation")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", timeout=timedelta(minutes=25))
    try:
        with ExitStack() as stack:
            benchmark(stack, count)
    finally:
        dist.destroy_process_group()
