"""Task 66 local projection probe, separate from the Newton training path.

Run with Code on PYTHONPATH. Each rank receives the same normalized g and
solved b in the same order. Split target columns, never training examples.
Use one instance per target. Windows uses shared memory for the scalar sum.
"""

import statistics
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy  # Windows requires NumPy before PyTorch.
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from probe_regbn_incremental import weight
from shared_code.fusion.selective import flat_regbn as reg


class SharedGroup:
    """Local multi-process reduction for Windows builds without Gloo sockets."""

    def __init__(self, rank, slots, barrier):
        self.rank, self.slots, self.barrier = rank, slots, barrier

    def reduce(self, value, op):
        self.slots[self.rank] = value.item()
        self.barrier.wait(timeout=120)
        value.fill_(op(self.slots))
        self.barrier.wait(timeout=120)


class IncrementalShard:
    """Keep authoritative factors on the host and cache only this rank's map."""

    def __init__(self, basis, coeff, moments, device, *, tile, resident, group=None):
        self.group = group
        if isinstance(group, SharedGroup):
            world, rank = len(group.slots), group.rank
        else:
            world = dist.get_world_size(group) if group is not None else 1
            rank = dist.get_rank(group) if group is not None else 0
        p, q = basis.size(1), coeff.size(1)
        if not 0 <= resident <= 1 or tile < 1 or q < world or len(basis) != len(coeff):
            raise ValueError("Invalid projection partition")
        self.cols = slice(q * rank // world, q * (rank + 1) // world)
        self.coeff = coeff[:, self.cols].cpu().clone()
        self.moments = moments.to(device).clone()
        self.full_width = q
        self.entries = p * q
        self.device = torch.device(device)
        self.pending = None
        self.tiles = []
        # Rebuild from checkpoint factors one tile at a time. Avoid allocating
        # a second dense projection, including during initialization.
        w = self.coeff.size(1)
        split = int(w * resident)
        for start, end, host in ((0, split, False), (split, w, True)):
            for j in range(start, end, tile):
                c = slice(j, min(j + tile, end))
                for i in range(0, p, tile):
                    r = slice(i, min(i + tile, p))
                    x = basis[:, r].to(device).T @ self.coeff[:, c].to(device)
                    self.tiles.append((r, c, x.cpu() if host else x, host))

    def _advance(self):
        # Apply the pending update while reading the old tile for the next
        # comparison. Host tiles cross the bus once each way per steady step.
        for r, c, storage, host in self.tiles:
            x = storage.to(self.device)
            if self.pending is not None:
                g, b, a = self.pending
                x.mul_(1 - a).add_(g[:, r].T @ b[:, c], alpha=a)
                if host:
                    storage.copy_(x)
            yield r, c, x
        self.pending = None

    @torch.no_grad()
    def update(self, g, b, ids, epoch):
        b = b[:, self.cols]
        total = self.moments.new_zeros(())
        for r, c, x in self._advance():
            total += (g[:, r].T @ b[:, c]).sub_(x).abs_().sum(dtype=torch.float64)
        if isinstance(self.group, SharedGroup):
            self.group.reduce(total, sum)
        elif self.group is not None:
            dist.all_reduce(total, op=dist.ReduceOp.SUM, group=self.group)
        change = total / self.entries  # Uneven shards require a global denominator.
        if not torch.isfinite(change):
            raise FloatingPointError("Nonfinite projection change")
        m, v = self.moments.unbind()
        m.mul_(0.9).add_(change, alpha=0.1)
        v.mul_(0.99).add_(change.square(), alpha=0.01)
        a = weight(self.moments, epoch)
        self.coeff.mul_(1 - a).index_add_(0, ids.cpu(), b.cpu(), alpha=a)
        # Checkpoints and validation use the current factors immediately.
        self.pending = g.clone(), b.clone(), a
        return change, a

    def small_map(self):
        """Flush and assemble a reduced test fixture only."""
        if self.entries > 1_000_000:
            raise ValueError("Fixture too large")
        out = self.coeff.new_empty(self.entries // self.full_width, self.coeff.size(1))
        for r, c, x in self._advance():
            out[r, c] = x.cpu()
        return out


def compare(dtype, device, resident, group):
    torch.manual_seed(66)
    n, p, q = 76, 83, 61
    basis = reg.normalized(torch.randn(n, p, dtype=dtype))
    held = torch.randn(8, p, dtype=dtype)
    ref = reg.Projection(n, q, 17**2 * basis.element_size(), "github")
    ref.coeff = ref.coeff.to(dtype)
    shard = IncrementalShard(basis, ref.coeff, ref.moments, device, tile=13,
                             resident=resident, group=group)
    maxima = {}

    def check(name, actual, expected):
        error = float((actual.cpu() - expected).abs().max() / expected.abs().max().clamp_min(1e-30))
        maxima[name] = max(maxima.get(name, 0.), error)
        if not error < (1e-11 if dtype == torch.float64 else 5e-5):
            raise AssertionError((name, error))

    original = reg.mean_change
    for step in range(12):
        epoch, batch = divmod(step, 3)
        if batch == 0:
            order = torch.randperm(n)
        ids = order[32 * batch:32 * (batch + 1)]
        g = basis[ids]
        f = torch.randn(len(ids), q, dtype=dtype)
        solved = reg.solve(g, reg.normalized(f), ref.penalties)
        observed = []

        def capture(*args):
            observed.append(original(*args))
            return observed[-1]

        with patch.object(reg, "solve", return_value=solved), patch.object(reg, "mean_change", capture):
            ref.project(g, basis, ids, f, 3e-5, epoch=epoch)
        change, a = shard.update(g.to(device), solved[0].to(device), ids, epoch)
        check("change", change, observed[0])
        check("weight", change.new_tensor(a), change.cpu().new_tensor(weight(ref.moments, epoch)))
        check("coeff", shard.coeff, ref.coeff[:, shard.cols])
        check("inference", (held @ basis.T) @ shard.coeff, ((held @ basis.T) @ ref.coeff)[:, shard.cols])
        if step == 5:
            # Restore from the original checkpoint format without pending tiles.
            shard = IncrementalShard(basis, ref.coeff, ref.moments, device, tile=13,
                                     resident=resident, group=group)
        if batch == 2:
            check("map", shard.small_map(), (basis.T @ ref.coeff)[:, shard.cols])
    if isinstance(group, SharedGroup):
        for name in maxima:
            value = torch.tensor(maxima[name], dtype=torch.float64)
            group.reduce(value, max)
            maxima[name] = value.item()
        if group.rank == 0:
            print(len(group.slots), "workers", dtype, resident, maxima, flush=True)
        return
    if group is not None:
        values = torch.tensor(list(maxima.values()), dtype=torch.float64, device=device)
        dist.all_reduce(values, op=dist.ReduceOp.MAX, group=group)
        maxima = dict(zip(maxima, values.tolist()))
    if group is None or dist.get_rank() == 0:
        print(device, dtype, resident, maxima, flush=True)


def worker(rank, world, url):
    torch.set_num_threads(1)
    if isinstance(url, tuple):
        for dtype in (torch.float64, torch.float32):
            compare(dtype, "cpu", 0.5 if world == 4 else 1., SharedGroup(rank, *url))
        return
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=world,
                            timeout=timedelta(seconds=120))
    try:
        for dtype in (torch.float64, torch.float32):
            compare(dtype, "cpu", 0.5 if world == 4 else 1., dist.group.WORLD)
    finally:
        dist.destroy_process_group()


def timing():
    # Same tiled algorithm in both modes, with synchronized wall time including
    # host copies and coefficient updates. No solver or network in this timing.
    torch.manual_seed(66)
    size = 4096
    basis = torch.randn(512, size)
    coeff = torch.zeros_like(basis)
    g = basis[:32].cuda()
    b = torch.randn(32, size, device="cuda")
    ids = torch.arange(32)
    for resident in (1., 0.5, 0.):
        shard = IncrementalShard(basis, coeff, torch.zeros(2, dtype=torch.float64),
                                 "cuda", tile=2048, resident=resident)
        samples = []
        for i in range(23):
            torch.cuda.synchronize()
            start = time.perf_counter()
            shard.update(g, b, ids, 0)
            torch.cuda.synchronize()
            if i >= 3:
                samples.append(1000 * (time.perf_counter() - start))
        print("resident", resident, "median ms", statistics.median(samples), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.__version__, flush=True)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        print(torch.cuda.get_device_name(), flush=True)
        for fraction in (1., 0.5, 0.):
            compare(torch.float32, "cuda", fraction, None)
        timing()
    for world in (4, 8):
        with tempfile.TemporaryDirectory() as root:
            url = (Path(root) / "store").as_uri()
            if sys.platform == "win32":
                ctx = mp.get_context("spawn")
                url = (ctx.RawArray("d", world), ctx.Barrier(world))
            mp.spawn(worker, args=(world, url), nprocs=world)
