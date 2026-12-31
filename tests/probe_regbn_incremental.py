"""Opt-in numerical and timing probe for task 66. No training or saved model writes.

Run with Code on PYTHONPATH. The cache here represents one dense projection
at reduced dimensions. Never allocate the full stability map on one device.
"""

import statistics
from unittest.mock import patch

import torch
from shared_code.fusion.selective import flat_regbn as reg


def weight(moments, epoch):
    m, v = moments
    mhat = m / (1 - 0.9 ** (epoch + 1))
    vhat = v / (1 - 0.99 ** (epoch + 1))
    return (0.02 * mhat / (vhat.sqrt() + 1e-8)).item()


def compare(dtype, *, steps, real_solve):
    # The reference and cache share each batch solve. Only the way we
    # reconstruct the previous projection for the MAE may differ.
    torch.manual_seed(66)
    n, p, q = (76, 83, 61) if real_solve else (16940, 39, 25)
    basis = reg.normalized(torch.randn(n, p, dtype=dtype))
    reference = reg.Projection(n, q, 17**2 * torch.empty((), dtype=dtype).element_size(), "github")
    reference.coeff = reference.coeff.to(dtype)
    coeff = torch.zeros_like(reference.coeff)
    moments = torch.zeros_like(reference.moments)
    cache = basis.T @ coeff
    maxima = dict(change=0., weight=0., map=0., inference=0., restart=0.)
    per_epoch = (n + 31) // 32
    held = torch.randn(8, p, dtype=dtype)
    original = reg.mean_change
    scale = 1. if real_solve else 1e-6
    tol = 1e-11 if dtype == torch.float64 else 5e-5

    def check(name, x, y):
        error = float((x - y).abs().max() / y.abs().max().clamp_min(1e-30))
        maxima[name] = max(maxima[name], error)
        assert error < tol, (name, error)

    for step in range(steps):
        epoch, batch = divmod(step, per_epoch)
        if not batch:
            order = torch.randperm(n)
        ids = order[32 * batch:32 * (batch + 1)]
        g = basis[ids]
        f = torch.randn(len(ids), q, dtype=dtype)
        if real_solve:
            solved = reg.solve(g, reg.normalized(f), reference.penalties)
        else:
            # Isolate drift over three full epochs using fixed synthetic
            # factors with small map entries, without timing the solver.
            solved = (f * (scale / len(ids)**0.5), 1., False)
        b = solved[0]
        new = g.T @ b
        delta = (new - cache).abs().mean(dtype=torch.float64)
        observed = []

        def capture(*args):
            observed.append(original(*args))
            return observed[-1]

        with patch.object(reg, "solve", return_value=solved), patch.object(reg, "mean_change", capture):
            prediction = reference.project(g, basis, ids, f, 3e-5, epoch=epoch)
        torch.testing.assert_close(prediction, (g @ g.T) @ b, rtol=0, atol=0)
        check("change", delta, observed[0])
        moments[0].mul_(0.9).add_(delta, alpha=0.1)
        moments[1].mul_(0.99).add_(delta.square(), alpha=0.01)
        a = weight(moments, epoch)
        check("weight", delta.new_tensor(a), delta.new_tensor(weight(reference.moments, epoch)))
        # Update only after the scalar from the entire map is known.
        cache.mul_(1 - a).add_(new, alpha=a)
        coeff.mul_(1 - a).index_add_(0, ids, b, alpha=a)
        check("map", cache, basis.T @ reference.coeff)
        check("inference", (held @ basis.T) @ coeff, (held @ basis.T) @ reference.coeff)
        if batch == per_epoch - 1:
            rebuilt = basis.T @ coeff
            check("restart", rebuilt, cache)
            cache = rebuilt
    print(dtype, steps, "solver" if real_solve else "synthetic factors", maxima, flush=True)


def check_shards():
    """Simulate uneven GPU shards on one device, with one weight per stream."""
    torch.manual_seed(66)
    basis = torch.randn(16940, 247, device="cuda")
    coeff = torch.randn(16940, 129, device="cuda") * 1e-10
    cache = [part.clone() for part in (basis.T @ coeff).tensor_split(8)]
    moments = torch.zeros(2, dtype=torch.float64, device="cuda")
    errors = []
    for step in range(32):
        ids = torch.randperm(len(basis), device="cuda")[:12 if step == 31 else 32]
        g = basis[ids]
        b = torch.randn(len(ids), 129, device="cuda") * 1e-7
        ref = reg.mean_change(g, b, basis, coeff, 4 * 256**2)
        new = [part @ b for part in g.T.tensor_split(8)]
        sums = [(x - y).abs().sum(dtype=torch.float64) for x, y in zip(new, cache)]
        # A distributed version must sum across devices before updating any tile.
        change = sum(sums) / (basis.size(1) * coeff.size(1))
        torch.testing.assert_close(change, ref, rtol=5e-5, atol=0)
        moments[0].mul_(0.9).add_(change, alpha=0.1)
        moments[1].mul_(0.99).add_(change.square(), alpha=0.01)
        a = weight(moments, 3)
        for x, y in zip(new, cache):
            y.mul_(1 - a).add_(x, alpha=a)
        coeff.mul_(1 - a).index_add_(0, ids, b, alpha=a)
        expected = basis.T @ coeff
        errors.append(float((torch.cat(cache) - expected).abs().max() / expected.abs().max()))
    assert max(errors) < 5e-5
    print("GPU shard reconstruction, max relative error", max(errors))


def timing():
    # One output tile with the actual history and batch dimensions. Exclude
    # the shared solver, coefficient update, validation, I/O and communication.
    torch.manual_seed(66)
    torch.backends.cuda.matmul.allow_tf32 = False
    print(torch.cuda.get_device_name(), torch.__version__)
    size = 2048
    basis, coeff, g, b = [torch.randn(rows, size, device="cuda") for rows in (16940, 16940, 32, 32)]
    cache = basis.T @ coeff

    def dense():
        new = g.T @ b
        change = (new - cache).abs_().mean(dtype=torch.float64)
        # Fixed weight for timing just the elementwise map update.
        cache.mul_(0.9873).add_(new, alpha=0.0127)
        return change

    def factored():
        return reg.mean_change(g, b, basis, coeff, 4 * size**2)

    for name, fn in (("factored", factored), ("incremental", dense)):
        samples = []
        for i in range(23):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            end.synchronize()
            if i >= 3:
                samples.append(start.elapsed_time(end))
        print(name, "median ms", statistics.median(samples), "range", min(samples), max(samples))


if __name__ == "__main__":
    torch.set_num_threads(2)
    for dtype in (torch.float64, torch.float32):
        compare(dtype, steps=24, real_solve=True)
        compare(dtype, steps=1590, real_solve=False)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        check_shards()
        timing()
