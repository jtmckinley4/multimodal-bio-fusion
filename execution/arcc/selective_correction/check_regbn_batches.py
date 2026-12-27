"""CPU feasibility replay for the archived E. coli seed 0 R2 fit. No predictor training."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "Code")]
from execution.arcc.selective_correction.run import fingerprint
from shared_code.fusion.selective import flat_regbn as flat, inputs, training
from shared_code.fusion.selective.redundancy import fixed_grid


def replay(data, fit):
    cfg = fit["identity"]["settings"]
    assert cfg["batch"] == 32 and cfg["seed"] == 0 and fit["arm"] == "R2"
    assert fingerprint([data.indices, data.groups, data.labels]) == fit["identity"]["cohort"]
    assert data.evidence == fit["identity"]["inputs"]
    assert len(data.indices["train"]) == 3010
    plans = {"32+2": (32, 2), "17+17": (17, 17), "34": (34,)}
    # Dropping the remainder retains exactly the first update of the 32+2 replay.
    history = {name: {m: [] for m in "DP"} for name in plans}
    rows = []
    for epoch, record in enumerate(fit["history"]):
        batches = list(training.batches(data.indices["train"], 32, cfg["seed"] + epoch))
        assert len(batches) == 95 and record["epoch"] == epoch
        tail = batches[-2] + batches[-1]
        revised = list(training.batches(data.indices["train"], 32, cfg["seed"] + epoch,
                                        redistribute_tail=True))
        assert revised == batches[:-2] + [tail[:17], tail[17:]]
        samples = [data.row(i) for i in tail]
        features = {m: flat.normalized(fixed_grid(samples, m, cfg["grid"][m])) for m in "RDP"}
        for name, sizes in plans.items():
            for m in "DP":
                # Condition the search on the archived first 93 batches of each epoch.
                prior = history[name][m]
                original = record["regbn_penalty_checks"][m]
                assert len(original) == 95
                prior.extend(x["penalty"] for x in original[:-2])
                start = 0
                for part, size in enumerate(sizes):
                    sl = slice(start, start + size)
                    check = {}
                    _, penalty, fallback = flat.solve(features["R"][sl], features[m][sl], prior, diagnostics=check)
                    assert fallback == (penalty == 0)
                    prior.append(penalty)
                    if name == "32+2":
                        expected = original[93 + part]
                        assert check["status"] == expected["status"]
                        assert abs(check["projection_norm"] - expected["projection_norm"]) < 1e-5
                    rows.append(dict(epoch=epoch + 1, plan=name, stream=m, part=part + 1,
                                     size=size, **check))
                    start += size
                assert start == len(tail)
    return rows


if __name__ == "__main__":
    folder = ROOT / "Code/stage4/results/regbn_diagnostics/1334819_0"
    source = (folder / "R2.json").read_bytes()
    assert hashlib.sha256(source).hexdigest() == "a79fc4529ca9d81b48d048bae0136937259e73e4680cda275cbb7fe5f13fa997"
    torch.set_num_threads(4)
    with ExitStack() as stack:
        data = inputs.coding(stack, ROOT / "Code/stage3/embeddings", "ecoli_proteins", "mrnafm")
        rows = replay(data, json.loads(source))
    print(Counter((r["plan"], r["stream"], r["status"]) for r in rows))
    if sys.argv[1:] == ["--verify"]:
        archived = json.loads((folder / "batch-replay.json").read_text())["records"]
        assert rows == archived
        print("Production batches and replay match all archived diagnostic records.")
        sys.exit(0)
    with (folder / "batch-replay.json").open("x", encoding="utf8") as out:
        json.dump(dict(torch=str(torch.__version__), records=rows), out, allow_nan=False, indent=2)
