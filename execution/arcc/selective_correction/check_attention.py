"""Section 4 checks for D on RPI2241 training rows. No optimizer or saved weights."""

import argparse
import json
import math
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from execution.arcc.selective_correction import run  # noqa: E402


@torch.no_grad()
def check_inference(net, rows, spans):
    """Exercise attention even when the untrained router would decline every block."""
    net.eval()
    baseline = net.predict([net.normalize(row) for row in rows])
    disabled, _ = net(rows, partitions=spans, force_null=True)
    torch.testing.assert_close(disabled, baseline, rtol=0, atol=0)
    usual_pad = run.model.pad

    def longer_pad(parts):
        values, valid = usual_pad(parts)
        return F.pad(values, (0, 0, 0, 3)), F.pad(valid, (0, 3), value=False)

    offset = net.offset.clone()
    try:
        net.offset.fill_(float("inf"))
        declined, routes = net(rows, partitions=spans)
        torch.testing.assert_close(declined, baseline, rtol=0, atol=0)
        if any(r[3] for row in routes for r in row):
            raise AssertionError("Expected all NULL decisions")
        net.offset.fill_(-float("inf"))
        first, choices = net(rows, partitions=spans)
        repeat, again = net(rows, partitions=spans)
        torch.testing.assert_close(first, repeat, rtol=0, atol=0)
        if choices != again or not all(r[3] for row in choices for r in row):
            raise AssertionError("Expected repeatable active routes")
        with patch.object(run.model, "pad", longer_pad):
            padded, changed = net(rows, partitions=spans)
        torch.testing.assert_close(first, padded, rtol=1e-4, atol=1e-5)
        for a, b in zip(choices, changed, strict=True):
            if [r[3] for r in a] != [r[3] for r in b]:
                raise AssertionError("Masked padding changed the selected partner")
        return float((first - padded).abs().max())
    finally:
        net.offset.copy_(offset)


def backward(trial, net, ids, micro, weight):
    """Accumulate the same batch-average gradient as Trial.fit without updating weights."""
    net.train()
    net.zero_grad(set_to_none=True)
    logits, routes = [], []
    for group in run.training.batches(ids, micro):
        output, stats = trial.forward(net, group, "train")
        targets = torch.tensor([trial.data.labels[i] for i in group], device=trial.device)
        loss = F.binary_cross_entropy_with_logits(output.flatten(), targets.float(), pos_weight=weight)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite D loss")
        (loss * (len(group) / len(ids))).backward()
        logits.append(output.detach())
        routes.extend([[r[3] for r in row] for row in stats])
    return torch.cat(logits), routes


def gradients(net):
    grads = {name: p.grad.detach().cpu().clone() for name, p in net.named_parameters()
             if p.grad is not None}
    norms = {}
    for layer in ("query", "key", "null", "project", "attn", "predict"):
        norm = math.sqrt(sum(float(g.double().square().sum()) for name, g in grads.items()
                             if name.startswith(layer + ".")))
        if not math.isfinite(norm) or norm == 0:
            raise AssertionError(f"Missing, zero or nonfinite gradient for {layer}")
        norms[layer] = norm
    return grads, norms


def check(trial, sizes=(1, 2, 4, 8), repeats=3):
    """Replay one shuffled training batch with identical initial weights and Gumbel draws."""
    cfg = trial.cfg
    ids = next(run.training.batches(trial.data.indices["train"], cfg.batch, cfg.seed))
    if trial.data.task != "binding" or sizes[0] != 1 or max(sizes) > len(ids):
        raise ValueError("Expected a binding batch and microbatch 1 as reference")
    torch.manual_seed(cfg.seed)
    net = trial.build("D")
    weight = trial.positive_weight()
    rows, spans = trial.load(ids[:2], "train", "D")
    pad_error = check_inference(net, rows, spans)
    cuda = trial.device.type == "cuda"
    results = []
    for micro in sizes:
        net.zero_grad(set_to_none=True)
        if cuda:
            torch.cuda.empty_cache()
        times = []
        for rep in range(repeats + 1):
            torch.manual_seed(cfg.seed)
            if cuda:
                torch.cuda.synchronize()
                if rep == 1:
                    torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            logits, routes = backward(trial, net, ids, micro, weight)
            if cuda:
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            if rep:
                times.append(elapsed)
        grads, norms = gradients(net)
        if micro == 1:
            ref_logits, ref_routes, ref_grads = logits.cpu(), routes, grads
        if routes != ref_routes:
            raise AssertionError(f"Microbatch {micro} changed sampled routes")
        torch.testing.assert_close(logits.cpu(), ref_logits, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(grads, ref_grads, rtol=1e-4, atol=1e-5)
        seconds = statistics.median(times)
        results.append(dict(microbatch=micro, median_seconds=seconds, pairs_per_second=len(ids)/seconds,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated() if cuda else None,
                            peak_reserved_bytes=torch.cuda.max_memory_reserved() if cuda else None,
                            gradient_norms=norms))
        print(json.dumps(results[-1], allow_nan=False), flush=True)
    return dict(training_rows=ids, positive_weight=float(weight), padding_max_error=pad_error,
                seed=cfg.seed, target=cfg.target, repeats=repeats, measurements=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["rpi-rna", "rpi-protein"])
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one allocated GPU")
    with ExitStack() as stack:
        data = run.inputs.pairs(stack, args.cache, ROOT / "Code/stage4/data/pairs/rpi2241",
                                run.CASES[args.case][1])
        trial = run.training.Trial(data, run.settings_for(args.case, 0), "cuda")
        result = check(trial)
        print("PASS D", json.dumps(dict(result, case=args.case, source=run.source(),
                                         gpu=torch.cuda.get_device_name(), torch=torch.__version__),
                                   allow_nan=False))
