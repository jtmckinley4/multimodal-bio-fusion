"""Feature-wise gates, including Gaussian CDF and PDF mixtures. Run this file for tests and a demo.

    gate = FeatureGate(nn.Linear(d, d), MGELU(3))
    update = gate(h)                    # MGELU(W_g h + b_g) * h
    z = base + out_proj(update)         # reuse your existing residual path

If the baseline already computes scores and multiplies by values, simply
replace its GELU activation with MGELU(3). Do not multiply by values twice.

MGELU(x) = x * sum_k pi[k] * Phi((x - mu[k]) / sigma[k]).
Phi is the standard normal CDF. The default activation is x times the mixture CDF.
Use bounded=True for the CDF alone or pdf=True for the global mixture
density alone. The PDF includes the inverse width and can exceed one. Residual addition lives in ExampleFusion.

For an input [B, L, D], B is batch size, L is sequence length, D is feature
width. Parameters are shared across features. ContextMGELU produces one
mixture per position, evaluated separately at every feature value. Its
context may be the input itself or an aligned sequence of width C.

Requires PyTorch 2.x. No dependencies outside PyTorch and the standard library.
"""

import math
from typing import Optional

import torch
from torch import Tensor, nn


def _check_k(k: int) -> None:
    if not isinstance(k, int) or k < 1:
        raise ValueError("num_components must be a positive integer")


def _zero_padding(x: Tensor, mask: Optional[Tensor]) -> Tensor:
    """True means valid. masked_fill also removes NaNs in padded entries."""
    if mask is None:
        return x
    if mask.dtype != torch.bool or mask.shape != x.shape[:2]:
        raise ValueError("mask must be boolean with shape [B, L]")
    if mask.device != x.device:
        raise ValueError("mask and input must be on the same device")
    return x.masked_fill(~mask.unsqueeze(-1), 0.0)


def _work_dtype(x: Tensor) -> torch.dtype:
    if not x.is_floating_point():
        raise TypeError("MGELU expects floating-point inputs")
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class _GaussianBank(nn.Module):
    """Shared parameterization for global and position-dependent mixtures."""

    def __init__(self, num_components: int, *, bounded: bool = False):
        super().__init__()
        _check_k(num_components)
        self.bounded = bounded
        self.pdf = False
        self.centered = False
        self.num_components = num_components
        # Distinct centers break component symmetry. K=1 starts at Phi or x*Phi.
        centers = (torch.zeros(1) if num_components == 1
                   else torch.linspace(-0.5, 0.5, num_components))
        self.mu = nn.Parameter(centers)
        self.log_sigma = nn.Parameter(torch.zeros(num_components))  # sigma=1

    def _evaluate(
        self, x: Tensor, logits: Tensor, delta_mu: Optional[Tensor] = None,
        delta_log_sigma: Optional[Tensor] = None,
    ) -> Tensor:
        # x has shape [..., D]. Mixture tensors are [K] or [..., K].
        # Keep the CDF, softmax and scale calculations in at least float32.
        dtype = _work_dtype(x)
        values = x.to(dtype)
        weights = logits.to(dtype).softmax(dim=-1)  # normalize over K only
        mu = self.mu.to(dtype)
        log_sigma = self.log_sigma.to(dtype)
        if delta_mu is not None:
            mu = mu + delta_mu.to(dtype)
        if delta_log_sigma is not None:
            log_sigma = log_sigma + delta_log_sigma.to(dtype)

        # Numerical guard for learned widths, not a bound on the activation.
        sigma = log_sigma.clamp(-7.0, 7.0).exp()

        # Add a feature axis to the mixture tensors and a component axis to x.
        # Example: [B,L,D,1] and [B,L,1,K] broadcast to [B,L,D,K].
        if weights.ndim > 1:
            weights = weights.unsqueeze(-2)
            mu = mu.unsqueeze(-2)
            sigma = sigma.unsqueeze(-2)
        t = (values.unsqueeze(-1) - mu) / sigma
        if self.pdf:
            density = torch.exp(-0.5 * t.square()) / (math.sqrt(2.0 * math.pi) * sigma)
            return (weights * density).sum(dim=-1).to(x.dtype)
        cdf = 0.5 * torch.erfc(-t / math.sqrt(2.0))
        factor = (weights * cdf).sum(dim=-1)
        if self.centered:
            return (2 * factor.clamp(0, 1) - 1).to(x.dtype)
        return (factor.clamp(0, 1) if self.bounded else values * factor).to(x.dtype)


class MGELU(_GaussianBank):
    """Elementwise activation with 3*K trainable scalars.

    Any floating input of shape [..., D] is supported. For sequences, an
    optional [B,L] boolean mask zeros padded outputs. Each output depends
    only on its own input value and the shared learnable parameters.
    centered=True returns 2*F(x)-1 with signed range [-1,1].
    MGELU(1, pdf=True) starts as the standard normal density.
    MGELU(1) starts as GELU. MGELU(1, bounded=True) starts as the normal CDF.
    """

    def __init__(self, num_components: int = 3, *, bounded: bool = False, pdf: bool = False,
                 centered: bool = False):
        if sum((bounded, pdf, centered)) > 1:
            raise ValueError("Choose just one of bounded, pdf or centered")
        super().__init__(num_components, bounded=bounded)
        self.pdf = pdf
        self.centered = centered
        self.logits = nn.Parameter(torch.zeros(num_components))  # uniform start

    def forward(self, x: Tensor, *, mask: Optional[Tensor] = None) -> Tensor:
        if mask is not None:
            if x.ndim != 3:
                raise ValueError("masked input must have shape [B, L, D]")
            x = _zero_padding(x, mask)
        return _zero_padding(self._evaluate(x, self.logits), mask)


def _spline_endpoints(heights: Tensor, left: Tensor):
    """Share one curve across groups of 128 scores during gradient accumulation."""
    # Direct indexing is cheap at inference. Avoid a large per-group gradient
    # buffer for unusual curves with more knots than scores in a group.
    if not torch.is_grad_enabled() or not heights.requires_grad or heights.numel() > 128:
        return heights[left], heights[left + 1]
    # Mina's interpolation is unchanged. Gather backward accumulates into
    # separate rows before expand backward sums them into the same J heights.
    # This changes floating-point reduction order, not the trainable parameters.
    count = left.numel()
    indices = left.reshape(-1)
    if count % 128:
        indices = nn.functional.pad(indices, (0, 128 - count % 128))
    indices = indices.reshape(-1, 128)
    rows = heights.expand(indices.size(0), -1)
    lo = rows.gather(1, indices).flatten()[:count].reshape_as(left)
    hi = rows.gather(1, indices + 1).flatten()[:count].reshape_as(left)
    return lo, hi


class LearnableSpline(nn.Module):
    """Piecewise-linear gate with fixed uniform knots and trainable signed heights.

    The endpoint heights extend constantly outside [-3,3]. The initial knot
    heights follow tanh(s/2). Each modality owns an independent curve.
    """
    def __init__(self, num_knots: int = 9):
        super().__init__()
        if type(num_knots) is not int or num_knots < 2:
            raise ValueError("num_knots must be an integer >= 2")
        self.register_buffer("knots", torch.linspace(-3., 3., num_knots))
        self.raw_heights = nn.Parameter(self.knots.clone() / 2)

    def forward(self, x: Tensor, *, mask: Optional[Tensor] = None) -> Tensor:
        if mask is not None:
            if x.ndim != 3:
                raise ValueError("masked input must have shape [B,L,D]")
            x = _zero_padding(x, mask)
        dtype = _work_dtype(x)
        knots = self.knots.to(dtype)
        heights = self.raw_heights.to(dtype).tanh()
        s = x.to(dtype).clamp(knots[0], knots[-1])
        left = torch.searchsorted(knots, s.contiguous(), right=True) - 1
        left = left.clamp(0, knots.numel() - 2)
        frac = (s - knots[left]) / (knots[left + 1] - knots[left])
        lo, hi = _spline_endpoints(heights, left)
        y = torch.lerp(lo, hi, frac)
        return _zero_padding(y.to(x.dtype), mask)


class ContextMGELU(_GaussianBank):
    """MGELU with a centered, noncausal 1D convolution over context tokens.

    context_dim is C, the width of the context sequence. It can differ from
    D when an explicit context is provided. Both sequences must already be
    aligned at the same L positions. No resampling/alignment is performed.

    mode='weights'  Conv1d predicts K logits per position. Means and widths
                    stay globally learned. K >= 2 is needed for context to
                    matter because softmax of a single logit is always 1.
    mode='full'     Conv1d predicts K logits and K offsets each for mu and
                    log_sigma. This can also condition a single Gaussian.

    The convolution is the context encoder and the parameter projection in
    one operation. A width of 5 sees i-2 through i+2. A width of 1 is a
    useful control with no neighboring tokens. Padding outside the sequence
    is zero. No information flows from a masked value into its neighbors.
    """

    def __init__(
        self, context_dim: int, num_components: int = 3,
        kernel_size: int = 5, mode: str = "weights", *, bounded: bool = False,
    ):
        super().__init__(num_components, bounded=bounded)
        if not isinstance(context_dim, int) or context_dim <= 0:
            raise ValueError("context_dim must be a positive integer")
        if not isinstance(kernel_size, int) or kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer")
        if mode not in ("weights", "full"):
            raise ValueError("mode must be 'weights' or 'full'")
        if mode == "weights" and num_components == 1:
            raise ValueError("weights mode needs at least two components")
        self.context_dim = context_dim
        self.mode = mode
        out_dim = num_components * (3 if mode == "full" else 1)
        self.router = nn.Conv1d(context_dim, out_dim, kernel_size,
                                padding=kernel_size // 2)
        # Small, nonzero weights permit context gradients at initialization.
        nn.init.normal_(self.router.weight,
                        std=0.1 / math.sqrt(context_dim * kernel_size))
        nn.init.zeros_(self.router.bias)

    def forward(
        self, x: Tensor, context: Optional[Tensor] = None, *,
        mask: Optional[Tensor] = None, context_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Return [B,L,D]. mask marks valid x positions. context_mask can
        additionally suppress missing context without removing the target.
        """
        if x.ndim != 3:
            raise ValueError("x must have shape [B, L, D]")
        x = _zero_padding(x, mask)
        c = x if context is None else context
        if c.ndim != 3 or c.shape[:2] != x.shape[:2] or c.size(-1) != self.context_dim:
            raise ValueError(f"context must have shape [B, L, {self.context_dim}] aligned with x")
        if not c.is_floating_point() or c.device != x.device:
            raise ValueError("context must be floating point and on the input device")
        # Apply masks BEFORE convolution, including for external context.
        if context is not None:
            c = _zero_padding(c, mask)
        c = _zero_padding(c, context_mask)
        # Conv1d expects [B,C,L]. Use the module dtype outside autocast.
        c = c.to(self.router.weight.dtype)
        params = self.router(c.transpose(1, 2)).transpose(1, 2)
        if self.mode == "weights":
            return _zero_padding(self._evaluate(x, params), mask)
        logits, delta_mu, delta_log_sigma = params.chunk(3, dim=-1)
        return _zero_padding(self._evaluate(x, logits, delta_mu, delta_log_sigma), mask)


class FeatureGate(nn.Module):
    """Apply an activation to gate scores, then multiply the value features.

    score is the existing gate projection, e.g. nn.Linear(input_dim, value_dim).
    Use nn.Identity() if the scores have already been computed. activation
    can be nn.Sigmoid(), nn.GELU(), MGELU(K), or ContextMGELU(...). Inputs are [B, L, D].

    If values is omitted, h supplies both the score inputs and the values.
    For a two-branch gate, pass values=value_proj(h) explicitly. The output
    is the gated update only. Keep normalization, output projection and any
    residual connection in the same places as in the original model.
    """

    def __init__(self, score: nn.Module, activation: nn.Module):
        super().__init__()
        self.score = score
        self.activation = activation

    def forward(
        self, h: Tensor, values: Optional[Tensor] = None, *,
        context: Optional[Tensor] = None, mask: Optional[Tensor] = None,
        context_mask: Optional[Tensor] = None, return_gate: bool = False,
    ):
        """Return g * values, or (g * values, g) for inspection.

        h and values share batch and sequence axes. The projection maps h
        to the width of values. Context defaults to h in contextual mode.
        True mask entries are valid. Gate values can be signed for GELU and unbounded MGELU.
        """
        if h.ndim != 3:
            raise ValueError("h must have shape [B, L, D]")
        h = _zero_padding(h, mask)
        v = h if values is None else _zero_padding(values, mask)
        scores = self.score(h)
        if scores.shape != v.shape or v.ndim != 3 or v.shape[:2] != h.shape[:2]:
            raise ValueError("scores and values must match exactly in [B, L, D_value]")
        if isinstance(self.activation, ContextMGELU):
            c = h if context is None else context
            g = self.activation(scores, context=c, mask=mask, context_mask=context_mask)
        else:
            if context is not None or context_mask is not None:
                raise ValueError("external context requires ContextMGELU")
            g = _zero_padding(self.activation(scores), mask)
        update = g * v
        return (update, g) if return_gate else update


def check_and_demo() -> None:
    """Run with python mgelu_gate.py. No external data or test package needed."""
    import copy
    torch.manual_seed(7)
    d = 8
    h = torch.randn(2, 9, d, dtype=torch.double, requires_grad=True)
    base = torch.randn(2, 9, d, dtype=torch.double)
    score = nn.Linear(d, d).double()
    out_proj = nn.Linear(d, d, bias=False).double()

    # Copy the baseline projection so the only change is the activation.
    reference = FeatureGate(score, nn.GELU())
    single = FeatureGate(copy.deepcopy(score), MGELU(1).double())
    y0 = base + out_proj(reference(h))
    y1 = base + out_proj(single(h))
    torch.testing.assert_close(y1, y0, rtol=1e-10, atol=1e-12)
    grad0 = torch.autograd.grad(y0.sum(), (h, *reference.score.parameters()))
    grad1 = torch.autograd.grad(y1.sum(), (h, *single.score.parameters()))
    for a, b in zip(grad0, grad1):
        torch.testing.assert_close(a, b, rtol=1e-10, atol=1e-12)

    # A local gate with a separate, aligned context stream and shared values.
    c = torch.randn(2, 9, 5, dtype=torch.double, requires_grad=True)
    valid = torch.arange(9)[None, :] < torch.tensor([[9], [6]])
    for activation in (MGELU(3), ContextMGELU(5, mode="weights"),
                       ContextMGELU(5, mode="full")):
        gate = FeatureGate(copy.deepcopy(score), activation.double())
        uses_context = isinstance(activation, ContextMGELU)
        kwargs = {"context": c} if uses_context else {}
        update, g = gate(h, mask=valid, return_gate=True, **kwargs)
        torch.testing.assert_close(update, g * h)
        torch.testing.assert_close(update[~valid], torch.zeros_like(update[~valid]))
        # A zero value branch must leave the base unchanged for any gate.
        zero = gate(h, values=torch.zeros_like(h), mask=valid, **kwargs)
        torch.testing.assert_close(base + out_proj(zero), base)
        z = base + out_proj(update)
        params = list(gate.parameters()) + ([c] if uses_context else [])
        grads = torch.autograd.grad(z[valid].square().mean(), params)
        for grad in grads:
            assert grad.isfinite().all() and grad.abs().sum() > 0
        print(type(activation).__name__, getattr(activation, "mode", "global"),
              "output shape", tuple(z.shape))

    # Separate projected values may have a different width from h.
    values = torch.randn(2, 9, 4, dtype=torch.double)
    split = FeatureGate(nn.Linear(d, 4), ContextMGELU(d)).double()
    expected = split.activation(split.score(h), context=h) * values
    torch.testing.assert_close(split(h, values), expected)
    print("Gate checks passed, including GELU equivalence at K=1 initialization.")


if __name__ == "__main__":
    check_and_demo()
