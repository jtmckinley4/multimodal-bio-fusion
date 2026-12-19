"""Compare pair execution on training rows only. No saved fits or test scores."""

from copy import deepcopy
from time import perf_counter

import torch
from torch.nn.functional import mse_loss

from shared_code.fusion import pair_models, pair_training


def _step(model, optimizer, batch, config):
    left, right, lm, rm, labels = batch
    optimizer.zero_grad(set_to_none=True)
    scores = []
    for start, stop in config.slices(len(labels)):
        sl = slice(start, stop)
        pred, _ = model(left[sl], right[sl], lm[sl], rm[sl])
        loss = mse_loss(pred, labels[sl])
        (loss * ((stop - start) / len(labels))).backward()
        scores.append(pred.detach())
    optimizer.step()
    return torch.cat(scores)


def _sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def compare(frame, split, embeddings, config, device):
    """Replay identical updates with dropout, checking every parameter after AdamW."""
    torch.manual_seed(config.seed)
    widths = {side: emb.width for side, emb in embeddings.items()}
    original = pair_models.build("interleaved_mamba", widths).to(device)
    fast = deepcopy(original)
    fast.fast_scan, fast.checkpoint_scan = True, False
    models = [original, fast]
    optimizers = [torch.optim.AdamW(m.parameters(), lr=config.lr,
                                   weight_decay=config.weight_decay) for m in models]
    train = pair_training.PairBatches(frame, split["indices"]["train"], embeddings,
                                      config, shuffle=True, seed=config.seed)
    cuda = torch.device(device).type == "cuda"
    # Sample across the length distribution without changing the training loader.
    batches = train._batches()
    pairs = frame.pairs
    def length(row):
        return sum(min(len(embeddings[s].tokens(pairs.iloc[row][s])), config.max_tokens)
                   for s in embeddings)
    sample = sorted(batches[:min(24, len(batches))], key=lambda rows: max(map(length, rows)))
    chosen = [sample[0], sample[len(sample) // 2], sample[-1]]
    times = [0., 0.]
    errors = dict(prediction=0., gradient=0., parameter=0.)

    def check(kind, name, a, b):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6, msg=lambda m: name + ' ' + m)
        delta = (a.detach() - b.detach()).abs().max().item()
        if not torch.isfinite(torch.tensor(delta)):
            raise ValueError(f"Nonfinite {name}")
        errors[kind] = max(errors[kind], delta)

    for step, rows in enumerate([chosen[1], *chosen]):
        start = perf_counter()
        data = pair_training.PairBatches(frame, rows, embeddings, config)
        batch = next(iter(data))[:5]
        prepared = perf_counter()
        tokens = int(batch[2].sum() + batch[3].sum())
        batch = tuple(x.to(device) for x in batch)
        _sync(device)
        print(f"Step {step} (0 warms up): {tokens} tokens, "
              f"prepare {prepared-start:.4f}s, transfer {perf_counter()-prepared:.4f}s")
        scores = []
        for i, model in enumerate(models):
            torch.manual_seed(config.seed + step)
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            _sync(device)
            start = perf_counter()
            scores.append(_step(model, optimizers[i], batch, config))
            _sync(device)
            elapsed = perf_counter() - start
            if step:
                times[i] += elapsed
            peak = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0
            print(f"  {['reference', 'optimized'][i]} {elapsed:.3f}s "
                  f"{tokens/elapsed:.0f} tokens/s, process peak {peak:.2f} GiB")
        check("prediction", "prediction", *scores)
        for name, a in original.named_parameters():
            b = fast.get_parameter(name)
            check("gradient", name, a.grad, b.grad)
            check("parameter", name, a, b)
    print("Maximum absolute differences:", errors)
    print(f"Paired updates passed. Training step speedup {times[0]/times[1]:.2f}x "
          "(excludes preparation, transfer, validation and epoch saves).")
