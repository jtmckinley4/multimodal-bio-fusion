"""Read one Stage 0 validation example without fitting, calibrating or writing results."""

import json
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import torch

from . import run


@torch.no_grad()
def check_attention(net, example, trace):
    """Compare explicit unpadded attention with the actual batched T3 corrections."""
    a = net.anchor
    z = net.normalize(example["vectors"])
    observed = trace["corrections"]
    selected = trace["selected"]
    if observed is None:
        if any(selected):
            raise AssertionError("A selected partner produced no correction tensor")
        return 0
    count = 0
    for i, route in enumerate(selected):
        if not route:
            torch.testing.assert_close(observed[i], torch.zeros_like(observed[i]), atol=0, rtol=0)
            continue
        (m, j), = route
        layer = net.attn[a + m]
        x = z[a][slice(*example["spans"][a][i])]
        y = z[m][slice(*example["spans"][m][j])]
        q, k, v = layer.q(x), layer.k(y), layer.v(y)
        weights = (q @ k.T / q.shape[-1] ** 0.5).softmax(dim=1)
        expected = layer.out((weights @ v).mean(dim=0))
        torch.testing.assert_close(observed[i], expected, atol=1e-5, rtol=1e-4)
        count += 1
    return count


def parameter_counts(net, *, frozen=False):
    """Group actual parameter tensors by their role in the T3 fit."""
    counts = {}
    for name, p in net.named_parameters():
        layer = name.split(".")[0]
        if layer == "attn":
            layer = "Correction output" if ".out." in name else "Cross-attention"
        else:
            layer = {"predict": "T0 prediction head", "project": "Router projections",
                     "query": "Queries", "key": "Keys", "null": "NULL score"}[layer]
        counts[layer] = counts.get(layer, 0) + p.numel()
        if p.requires_grad == frozen:
            raise ValueError(f"Unexpected gradient setting for {name}")
    return counts


def validation_example(case, cfg, cache, folder, position=0):
    """Use the configured cohort and fixed validation order. Missing fits stay pending."""
    key, rna, anchor, allowed = run.CASES[case]
    if "T3" not in allowed or anchor != cfg.anchor or cfg.policy != "P1" or cfg.randomized:
        raise ValueError("Choose a Stage 0 case with its designated anchor and uniform blocks")
    folder = Path(folder) / f"seed{cfg.seed}"
    with ExitStack() as stack, torch.random.fork_rng(devices=[]), torch.no_grad():
        data = run.inputs.coding(stack, Path(cache), key, rna)
        trial = run.training.Trial(data, cfg, "cpu")
        return _inspect(trial, folder, case, position)


def _inspect(trial, folder, case, position):
    data, cfg = trial.data, trial.cfg
    ids = data.indices["val"]
    if not 0 <= position < len(ids):
        raise ValueError("Choose a position within the validation split")
    i = ids[position]
    rows, spans = trial.load([i], "val", "T3")
    anchor = trial.build("T0").requires_grad_(False).eval()
    net = trial.build("T3")
    example = dict(row=i, truth=data.labels[i], texts=data.texts(i), vectors=rows[0],
                   spans=spans[0], parameters=parameter_counts(anchor, frozen=True)
                   | parameter_counts(net))
    # No predictions from newly initialized parameters are ever displayed.
    if not (folder / "T0.json").is_file():
        return example
    record = json.loads((folder / "T0.json").read_text())
    identity = record["identity"]
    expected = dict(case=case, settings=asdict(cfg), task=data.task, outputs=data.outputs,
                    widths=trial.widths, inputs=data.evidence,
                    cohort=run.fingerprint([data.indices, data.groups, data.labels]))
    if any(run.fingerprint(identity[k]) != run.fingerprint(v) for k, v in expected.items()):
        raise ValueError("Saved T0 configuration or input identity differs from this example")
    for arm in ("T0", "T3"):
        path = folder / f"{arm}.json"
        if not path.is_file():
            return example
        fit = json.loads(path.read_text())
        result = fit["result"]
        if (fit["arm"] != arm or fit["split"] != "val" or fit["identity"] != identity
                or result["rows"] != ids or result["truth"] != [data.labels[j] for j in ids]
                or result["groups"] != [data.groups[j] for j in ids]):
            raise ValueError(f"{arm} does not match the validation cohort")
        if arm == "T0":
            example["base"] = torch.tensor(result["predictions"][position]).reshape(-1)
            continue
        if fit["dependencies"]["T0"] != record["weights_sha256"]:
            raise ValueError("T3 used a different frozen predictor")
        example["checks"] = dict(fit.get("anchor_checks", {}))
        example["checks"]["T3 optimizer verified"] = fit.get("optimizer_verified", "Not recorded")
        matches = result["forced_null"] == record["result"]["predictions"]
        if not matches:
            raise ValueError("Forcing NULL did not reproduce the saved T0 predictions")
        example["checks"]["Forced NULL reproduces T0"] = matches
    if not (folder / "T3.pt").is_file():
        return example
    if identity["source"] != run.source():
        raise ValueError("Use the source revision that produced the saved weights")
    net, _ = run.load_fit(folder, "T3", identity, trial)
    trace = {}
    pred, routes = net(rows, bases=example["base"][None], partitions=spans, trace=trace)
    torch.testing.assert_close(pred[0].reshape(-1), torch.tensor(result["predictions"][position]).reshape(-1),
                               atol=1e-5, rtol=1e-4)
    chosen = [r[3] for r in routes[0]]
    if run.fingerprint(chosen) != run.fingerprint([r[3] for r in result["routes"][position]]):
        raise ValueError("Replayed routes differ from the saved validation decisions")
    trace.update(selected=chosen, prediction=pred[0].reshape(-1))
    trace["attention_checked"] = check_attention(net, example, trace)
    example["trace"] = trace
    return example
