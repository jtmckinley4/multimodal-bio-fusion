"""Check sigmoid saturation from raw pre-sigmoid scores, or inspect residual gates."""
import csv
from pathlib import Path

import torch


def _select(x, valid):
    x = x.detach().double()
    if valid is not None:
        if valid.dtype != torch.bool or valid.shape != x.shape[:valid.ndim]:
            raise ValueError("Use a boolean mask matching the leading axes of the scores")
        x = x[valid]
    x = x.flatten()
    if not len(x) or not torch.isfinite(x).all():
        raise ValueError("Supply at least one finite value and mask padding")
    return x


@torch.no_grad()
def sigmoid_summary(logits, valid=None):
    """Use per-example logits before sigmoid, one modality at a time.

    Accepts [B], [B,L] or [B,L,D]. Optional mask matches leading axes.
    Returns proportions (0 to 1). Thresholds are descriptive only.
    """
    s = _select(logits, valid)
    a = s.sigmoid()
    slope = a * (1-a)
    return dict(n=s.numel(), logit_mean=s.mean().item(), logit_sd=s.std(unbiased=False).item(),
                gate_mean=a.mean().item(), gate_sd=a.std(unbiased=False).item(),
                mean_slope=slope.mean().item(),
                frac_above_095=(a > .95).double().mean().item(),
                frac_below_005=(a < .05).double().mean().item(),
                frac_slope_below_001=(slope < .01).double().mean().item())


@torch.no_grad()
def gate_summary(fusion, streams, masks, *, router_mean=None):
    """One eval batch. Use the actual gated coefficients and capture score logits."""
    if fusion.training:
        raise ValueError("Set the fusion layer to eval mode before diagnostics")
    scores, handles = {}, []
    def save(name):
        def hook(module, inputs, output):
            scores[name] = output.detach()
        return hook
    try:
        for name, gate in fusion.gates.items():
            handles.append(gate.score.register_forward_hook(save(name)))
        _, gates = fusion(streams, masks, return_gates=True, router_mean=router_mean)
    finally:
        for h in handles:
            h.remove()
    rows = []
    for name, tensor in gates.items():
        valid = masks[name]
        if not valid.any():
            continue
        g = _select(tensor, valid)
        h = _select(streams[name], valid)
        scale = fusion.scales[name].item()
        multiplier = 1 + scale*g
        row = dict(variant=fusion.variant, modality=name, n=g.numel(),
                   residual_scale=scale, gate_mean=g.mean().item(),
                   gate_sd=g.std(unbiased=False).item(),
                   multiplier_mean=multiplier.mean().item(),
                   multiplier_sd=multiplier.std(unbiased=False).item(),
                   update_to_input_norm=((scale*g*h).norm()/h.norm().clamp_min(1e-12)).item())
        if fusion.variant == "sigmoid":
            row.update(sigmoid_summary(scores[name], valid))
        if fusion.variant in ("centered_mgelu", "spline"):
            row.update(frac_gate_negative=(g < 0).double().mean().item(),
                       frac_suppressed=(multiplier.abs() < 1).double().mean().item(),
                       frac_amplified=(multiplier.abs() > 1).double().mean().item(),
                       frac_sign_flip=(multiplier < 0).double().mean().item())
        if fusion.variant == "spline":
            s = _select(scores[name], valid)
            row["frac_outside_knots"] = (s.abs() > 3).double().mean().item()
        if fusion.variant == "pdf_mgelu":
            activation = fusion.gates[name].activation
            row.update(gate_max=g.max().item(), frac_above_1=(g > 1).double().mean().item(),
                       min_sigma=activation.log_sigma.float().clamp(-7, 7).exp().min().item())
        rows.append(row)
    return rows


def save_stats(rows, path):
    """Write gate_summary rows, optionally annotated with batch, seed or dataset."""
    if not rows:
        raise ValueError("No valid observations to export")
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
