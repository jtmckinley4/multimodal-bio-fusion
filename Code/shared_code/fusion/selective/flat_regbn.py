"""Mina §9.2 in row-vector notation. Only the predictor learns by backpropagation."""

import math
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F


def default_grid(case):
    """Coding inputs retain 999 nucleotides. Partner caches reserve two framing tokens."""
    if case in ("ecoli-rna", "stability"):
        return {"D": 333, "R": 333, "P": 333}
    if case in ("rpi-rna", "rpi-protein"):
        return {"R": 1022, "P": 1022}
    raise ValueError(f"No RegBN grid for {case}")


def history_bytes(widths, lengths, count):
    """One shared conditioning basis and one coefficient matrix per other stream."""
    return 4 * count * sum(width * lengths[m] for m, width in widths.items())


def normalized(grid):
    flat = grid.flatten(1)
    return F.layer_norm(flat, (flat.shape[1],))


def choose_penalty(candidates):
    """Released compute() acceptance bounds, applied to the Section 9 norm error."""
    valid = [(error, lam) for lam, error in candidates
             if 0 < lam < 1e8 and math.isfinite(error)]
    if not valid:
        return 0.0
    error, lam = min(valid, key=lambda pair: pair[0])
    return lam if error < 10 * 0.05 else 0.0


def verify_penalty(values, energy, penalty):
    """Independent scalar bisection using the same retained spectrum, never a replacement fit."""
    terms = list(zip(values.tolist(), energy.tolist()))

    def norm(lam):
        return math.sqrt(math.fsum(e / (v + lam)**2 for v, e in terms))

    actual = norm(penalty)
    reference = None
    if norm(0.) <= 1.:
        reason = "no_positive_root"
    elif norm(1e8) >= 1.:
        reason = "root_outside_bounds"
    else:
        lo, hi = 0., 1e8
        for _ in range(80):
            mid = (lo + hi) / 2
            if norm(mid) > 1.:
                lo = mid
            else:
                hi = mid
        reference = (lo + hi) / 2
        if penalty == 0:
            reason = "search_rejected"
        elif abs(actual - 1.) > 1e-5:
            reason = "norm_mismatch"
        elif not math.isclose(penalty, reference, rel_tol=1e-5, abs_tol=1e-8):
            reason = "penalty_mismatch"
        else:
            reason = "verified"
    return dict(penalty=penalty, projection_norm=actual, norm_error=abs(actual - 1.),
                reference_penalty=reference, status=reason)


@torch.enable_grad()
def search(values, energy, history, *, diagnostics=None):
    """Optimize one scalar on CPU. The encoder features and predictor stay detached."""
    values, energy = values.detach().cpu(), energy.detach().cpu()
    # Optimize t = lambda / scale. Wide flattened inputs can make the slope
    # per unit of lambda tiny even when the projection norm is far from one.
    scale = values.mean().item()
    starts = [1., 100., 1000.]
    if history:
        starts.append(median(history))
    candidates = []
    for start in dict.fromkeys(starts):
        t = values.new_tensor(start / scale, requires_grad=True)
        optimizer = torch.optim.LBFGS([t], lr=1., max_iter=25, tolerance_grad=1e-5,
                                      tolerance_change=1e-9, line_search_fn="strong_wolfe")

        def error():
            # Line search can propose negative penalties. Evaluate the boundary
            # there, then reject nonpositive final estimates as in the release.
            norm = torch.linalg.vector_norm(energy.sqrt() / (values + scale * t.clamp_min(0)))
            return (norm - 1).abs()

        def closure():
            optimizer.zero_grad()
            loss = error()
            loss.backward()
            return loss

        optimizer.step(closure)
        candidates.append((scale * t.item(), error().item()))
    penalty = choose_penalty(candidates)
    check = verify_penalty(values, energy, penalty)
    if diagnostics is not None:
        diagnostics.update(check, scale=scale)
    return penalty


def solve(g, f, history=(), *, diagnostics=None):
    """Return B such that W_hat = g.T @ B, without constructing W_hat.

    For eigenvalues s² of g @ g.T and rotated targets U.T @ f,
    ||W_hat||² = sum_i s_i² ||(U.T @ f)_i||² / (s_i² + lambda)².
    L-BFGS minimizes the absolute norm error without allocating the map.
    A rejected search uses the unregularized minimum-norm solution.
    """
    x, y = g.double(), f.double()
    values, u = torch.linalg.eigh(x @ x.T)
    keep = values > values.max() * max(x.shape) * torch.finfo(x.dtype).eps
    values, u = values[keep], u[:, keep]
    if not len(values):
        raise ValueError("RegBN conditioning batch has zero rank")
    rotated = u.T @ y
    energy = values * rotated.square().sum(1)
    penalty = search(values, energy, history, diagnostics=diagnostics)
    b = u @ (rotated / (values[:, None] + penalty))
    return b.to(f.dtype), penalty, penalty == 0.0


def mean_change(g, b, basis, coeff, tile_bytes):
    """Exact entrywise MAE in tiles. Neither a sampled nor a Frobenius distance."""
    size = math.isqrt(tile_bytes // g.element_size())
    total = g.new_zeros((), dtype=torch.float64)
    for i in range(0, g.size(1), size):
        left = slice(i, i + size)
        for j in range(0, b.size(1), size):
            right = slice(j, j + size)
            tile = g[:, left].T @ b[:, right]
            if len(basis):
                tile.addmm_(basis[:, left].T, coeff[:, right], alpha=-1)
            total += tile.abs_().sum(dtype=torch.float64)
            del tile
    return total / (g.size(1) * b.size(1))


class Projection(nn.Module):
    """One coefficient row per frozen training example, shared across epochs."""

    def __init__(self, count, width, tile_bytes, update="mina"):
        super().__init__()
        if update not in ("mina", "github"):
            raise ValueError("Unknown RegBN projection update")
        self.update = update
        if count <= 0 or tile_bytes < 4:
            raise ValueError("RegBN needs space for at least one FP32 tile entry")
        self.tile_bytes = tile_bytes
        self.penalties = []  # Training-only history for the next median start.
        self.penalty_checks = []  # One epoch of scalar diagnostics, excluded from inference.
        self.register_buffer("coeff", torch.zeros(count, width))
        self.register_buffer("moments", torch.zeros(2, dtype=torch.float64))
        self.register_buffer("updates", torch.zeros((), dtype=torch.long))
        self.register_buffer("zero_penalty", torch.zeros((), dtype=torch.long))

    @property
    def fallbacks(self):
        return self.zero_penalty.item()

    @torch.no_grad()
    def project(self, raw, basis, indices, f, lr, *, epoch=0):
        # Only omit exactly zero rows, including rows not yet visited.
        if self.training and (not math.isfinite(lr) or lr < 0):
            raise ValueError("Expected a finite nonnegative optimizer learning rate")
        active = torch.linalg.vector_norm(self.coeff, ord=float("inf"), dim=1).nonzero().flatten()
        if len(active) * 4 < len(basis):
            old_g, old_b = basis[active], self.coeff[active]
        else:
            old_g, old_b = basis, self.coeff
        if not self.training:
            if not self.updates.item():
                raise ValueError("Inference requires a fitted RegBN projection")
            return (raw @ old_g.T) @ old_b

        g = basis[indices]
        check = {}
        b, penalty, fallback = solve(g, normalized(f), self.penalties, diagnostics=check)
        change = mean_change(g, b, old_g, old_b, self.tile_bytes)
        if not torch.isfinite(change):
            raise FloatingPointError("RegBN projection change is nonfinite")
        self.penalties.append(penalty)
        self.penalty_checks.append(check)
        self.zero_penalty.add_(int(fallback))
        self.updates.add_(1)
        t = self.updates.item()
        m, v = self.moments.unbind()
        m.mul_(0.9).add_(change, alpha=0.1)
        v.mul_(0.99).add_(change.square(), alpha=0.01)
        if self.update == "github":
            # RegBN.py@38db2fa update_W takes the zero-based epoch on every batch.
            mhat = m / (1 - 0.9**(epoch + 1))
            vhat = v / (1 - 0.99**(epoch + 1))
            current = (0.02 * mhat / (vhat.sqrt() + 1e-8)).item()
            previous = 1 - current
        else:
            # Mina §9.2 / Eq. 5 uses the batch step and current model learning rate.
            ratio = (m / (1 - 0.9**t)) / (v / (1 - 0.99**t) + 1e-8).sqrt()
            previous = (lr * ratio).item()
            current = 1 - previous
        self.coeff.mul_(previous)
        self.coeff.index_add_(0, indices, b, alpha=current)
        return (raw @ g.T) @ b
