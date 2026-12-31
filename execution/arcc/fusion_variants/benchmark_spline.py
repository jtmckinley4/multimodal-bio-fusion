"""Time isolated, disposable Adam steps against the original Newton package.

Run from execution/residual-feature-gates with this script and the candidate
mgelu_gate.py staged together in a separate directory. No fit or state is saved.
"""
import copy
from contextlib import closing
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np
import torch

SNAPSHOT = "e553e41567cd2428dd76511e01f71b39e8b356c29c1686c963a6823580a48a17"
CHECKPOINT = "15cf31cfd92a104d6a31777ba40dfd9f9b6adcde053ef0d37070e4987d308c12"


def step(model, saved, batch, criterion, candidate):
    # Both arms begin at the same epoch with identical Adam moments and dropout.
    model = copy.deepcopy(model).cuda().train()
    if candidate:
        from mgelu_gate import LearnableSpline
        for gate in model.fusion.layer.gates.values():
            replacement = LearnableSpline().cuda()
            replacement.load_state_dict(gate.activation.state_dict())
            gate.activation = replacement
    opt = torch.optim.Adam(model.parameters())
    opt.load_state_dict(copy.deepcopy(saved["optimiser"]))
    torch.manual_seed(46)
    features = []
    hook = model.fusion.register_forward_hook(lambda m, args, out: features.append(out[0].detach()))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, mid, end = (torch.cuda.Event(enable_timing=True) for _ in range(3))
    start.record()
    logits, _ = model(batch)
    loss = criterion(logits, batch.labels)
    mid.record()
    loss.backward()
    opt.step()
    end.record()
    end.synchronize()
    hook.remove()
    timing = (start.elapsed_time(mid), mid.elapsed_time(end), start.elapsed_time(end))
    print("grouped" if candidate else "original", "forward/backward+Adam/total ms", timing,
          "peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)
    tensors = {"fusion": features[0].cpu(), "logits": logits.detach().cpu(), "loss": loss.detach().cpu()}
    for name, p in model.named_parameters():
        tensors["parameter/" + name] = p.detach().cpu()
        tensors["gradient/" + name] = p.grad.cpu()
        for key, value in opt.state[p].items():
            tensors[key + "/" + name] = value.cpu()
    return timing[-1], tensors


def compare(ref, new):
    assert ref.keys() == new.keys()
    limits = dict(fusion=0, logits=0, loss=0, step=0, parameter=1e-7,
                  gradient=1e-8, exp_avg=1e-9, exp_avg_sq=1e-10)
    errors = dict.fromkeys(limits, 0.)
    for key, value in ref.items():
        field = key.split("/")[0]
        errors[field] = max(errors[field], (value - new[key]).abs().max().item())
    print("max absolute differences", errors)
    for key, value in ref.items():
        field = key.split("/")[0]
        relative = 1e-5 if field in ("gradient", "exp_avg", "exp_avg_sq") else 0.
        torch.testing.assert_close(value, new[key], rtol=relative, atol=limits[field],
                                   msg=lambda msg: key + " " + msg)


def main():
    root = Path.cwd()
    sys.path[:0] = [str(root), str(root / "Code")]
    import run_fusion_variants as runner
    if runner.verify_package(root) != SNAPSHOT:
        raise ValueError("Unexpected reference implementation")
    runner.activate(root)
    from shared_code.fusion import blf, token_embeddings, train
    from shared_code.fusion.residual_gates import panel
    import mgelu_gate
    assert Path(mgelu_gate.__file__).resolve().parent == Path(__file__).resolve().parent
    print(torch.__version__, runner.check_gpu(torch, runner.EXPECTED_GPU),
          "candidate", runner.sha256(Path(mgelu_gate.__file__)))
    folder = Path(os.environ["ARCC_RESULTS_ROOT"]) / "ecoli_proteins"
    checkpoint, = folder.glob("*__residual_v1_spline_j9__*seed0.checkpoint")
    if runner.sha256(checkpoint) != CHECKPOINT:
        raise ValueError("Unexpected pilot checkpoint")
    with torch.serialization.safe_globals([np.ndarray, np.dtype, np._core.multiarray._reconstruct,
                                          type(np.dtype("uint32"))]):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    train._validate_checkpoint_payload(saved, saved["identity"], checkpoint)
    streams, caches = runner.read_inputs(root, "ecoli_proteins", Path(os.environ["ARCC_CACHE_ROOT"]),
                                         token_embeddings.CacheVerification())
    with closing(streams):
        assert caches == saved["identity"]["inputs"]["caches"]
        cfg = train.TrainConfig(**runner.SETTINGS, seed=0)
        model = blf.build(streams, panel.DESIGNS["spline"], **runner.SETTINGS)
        model.load_state_dict(saved["model"])
        criterion = train.loss_function(streams.task)
        batch = next(iter(blf.loader(streams, "train", batch_size=cfg.batch_size, seed=0))).to("cuda")
    print("epoch", saved["epoch"], "batch", len(batch.labels), "max codons", int(batch.codons.max()))
    times = {False: [], True: []}
    for i in range(4):
        pair = {}
        for candidate in ([True, False] if i % 2 else [False, True]):
            elapsed, pair[candidate] = step(model, saved, batch, criterion, candidate)
            if i:
                times[candidate].append(elapsed)
        compare(pair[False], pair[True])
    before, after = map(median, times.values())
    print("PASS median step ms", before, after, "speedup", before / after)


if __name__ == "__main__":
    main()
