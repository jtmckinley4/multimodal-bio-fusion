"""Replay saved E. coli validation checkpoints. No training or recalibration."""
import contextlib
import hashlib
import json
from pathlib import Path
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "Code")]
from execution.arcc.selective_correction import run
from shared_code.fusion.selective import inputs, training


def margins(trace):
    scores = trace["scores"]
    top = torch.stack([scores[:, [j for j, (n, _) in enumerate(trace["candidates"]) if n == m]]
                       .amax(1) for m in ("D", "R")], 1)
    null = trace["null"] + trace["offset"]
    return torch.cat([top, null[:, None]], 1).numpy()


def summarize(scores):
    dna, rna, null = scores.T
    return dict(blocks=len(dna), rna_over_dna=int(sum(rna > dna)),
                rna_over_null=int(sum(rna > null)),
                rna_wins=int(sum(rna > np.maximum(dna, null))),
                dna_wins=int(sum((dna >= rna) & (dna > null))),
                median_rna_minus_dna=float(np.median(rna - dna)),
                median_rna_minus_null=float(np.median(rna - null)),
                median_dna_minus_null=float(np.median(dna - null)))


@torch.inference_mode()
def replay(data, folder, seed, repeats):
    path = folder / f"seed{seed}"
    record = json.loads((path / "out-of-fold-T3.json").read_bytes())
    base = json.loads((path / "T0.json").read_bytes())
    identity = record["identity"]
    assert data.evidence == identity["inputs"]
    assert run.fingerprint([data.indices, data.groups, data.labels]) == identity["cohort"]
    assert base["weights_sha256"] == record["dependencies"]["T0"]
    ids = data.indices["val"]
    assert base["result"]["rows"] == record["result"]["rows"] == ids
    truth = np.array([data.labels[i] for i in ids])
    assert np.array_equal(truth, record["result"]["truth"])
    trial = training.Trial(data, training.Settings(**identity["settings"]), "cpu")
    model = trial.build("T3")
    file = path / "out-of-fold-T3.pt"
    assert hashlib.sha256(file.read_bytes()).hexdigest() == record["weights_sha256"]
    model.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
    model.eval()
    assert float(model.offset) == record["offset"]
    original = np.array(record["result"]["predictions"])
    anchor = torch.tensor(base["result"]["predictions"])
    normalized, parts, strata = {}, {}, defaultdict(list)
    for i in ids:
        rows, spans = trial.load([i], "val", "T3")
        normalized[i] = model.normalize(rows[0])
        parts[i] = spans[0]
        strata[len(parts[i]["P"])].append(i)

    def evaluate(kind, repeat):
        generator = torch.Generator().manual_seed(10000 + repeat)
        donors = {}
        if kind == "donor":
            donors = training.donors(ids, 20000 + repeat)
        elif kind == "matched":
            for k, group in strata.items():
                donors.update(training.donors(group, 30000 + 100*k + repeat))
        if donors:
            assert sorted(donors.values()) == sorted(ids)
            assert all(data.groups[i] != data.groups[donors[i]] for i in ids)
        predictions, traces = [], []
        for j, i in enumerate(ids):
            x, spans = normalized[i].copy(), parts[i].copy()
            for m in ("D", "R"):
                if kind == "positions":
                    x[m] = x[m][torch.randperm(len(x[m]), generator=generator)]
                if donors:
                    x[m], spans[m] = normalized[donors[i]][m], parts[donors[i]][m]
            trace = {} if kind == "replay" else None
            # Use the existing T3 computation on independently partitioned streams.
            out, _ = model.transform(x, spans, 1.0, None, trace=trace)
            predictions.append(anchor[j] if out["P"] is None else anchor[j] + out["P"])
            if trace is not None:
                traces.append(margins(trace))
        logits = torch.stack(predictions).numpy()
        assert np.isfinite(logits).all()
        pred = logits.argmax(1)
        result = dict(correct=int(sum(pred == truth)), changed=int(sum(pred != original.argmax(1))),
                      classes="".join(map(str, pred)))
        if traces:
            assert not result["changed"]
            result.update(max_logit_error=float(abs(logits-original).max()),
                          margins=summarize(np.concatenate(traces)))
        return result

    panel = dict(seed=seed, source=record["weights_sha256"], epoch_index=record["best_epoch"],
                 anchor_correct=int(sum(anchor.numpy().argmax(1) == truth)), replay=evaluate("replay",0))
    print(seed, panel["replay"]["margins"], flush=True)
    for kind in ("positions", "matched", "donor"):
        panel[kind] = [evaluate(kind, j) for j in range(repeats)]
        print(seed, kind, np.mean([r["correct"] for r in panel[kind]]), flush=True)
    return panel


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = ROOT / "Code/stage4/results/selective/ecoli-protein/P1/anchor-controls"
    with contextlib.ExitStack() as stack:
        data = inputs.coding(stack, ROOT / "Code/stage3/embeddings", "ecoli_proteins", "rnafm")
        results = [replay(data, folder, seed, 12) for seed in range(3)]
    with (folder / "routing-replay.json").open("x", encoding="utf8") as output:
        json.dump(results, output, indent=2, allow_nan=False)
        output.write("\n")
