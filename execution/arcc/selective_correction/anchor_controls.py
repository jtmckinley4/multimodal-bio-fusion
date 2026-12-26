"""Supplementary E. coli protein-anchor comparisons. Validation only, outside Stage 0."""

import argparse
import hashlib
import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import run
from shared_code.fusion import logit_correction
from shared_code.fusion.selective import inputs, report, training

CASE = "ecoli-protein"
MODES = ("in-sample", "out-of-fold")
ARMS = ("constant", "T2", "T3", "T4", "T5")
REUSED = ARMS[1:]
NEW = {"in-sample": ("constant",), "out-of-fold": ARMS}

# Newton 1334776, seeds 0-2. Each fingerprint covers the complete parsed
# T0 and T2-T5 validation records, independent of JSON file line endings.
ARCHIVE = (
    "b165d121503062680d6767d17f3858452832eb7298794cb2ce1d984498251797",
    "71f7a781a52462af8294a3ef50b31f1ba334c4741cd57d82a0c870aed6c36435",
    "4511252926495d4544673120315e3b407d677becebdd0ed976cebcb342c6b934",
)


def primary_records(primary, seed):
    """Read the reviewed validation records in place, retaining their original identities."""
    folder = primary / f"seed{seed}"
    records = {arm: json.loads((folder / f"{arm}.json").read_text())
               for arm in ("T0", *REUSED)}
    if run.fingerprint(records) != ARCHIVE[seed]:
        raise ValueError("Unverified Stage 0 records. Check the original 1334776 return.")
    base = records["T0"]
    for arm, record in records.items():
        if (record["arm"] != arm or record["split"] != "val"
                or record["identity"] != base["identity"]
                or record["identity"]["settings"]["seed"] != seed
                or any(record["result"][key] != base["result"][key]
                       for key in ("rows", "groups", "truth"))
                or (arm != "T0" and record["dependencies"]["T0"] != base["weights_sha256"])):
            raise ValueError(f"Unmatched primary {arm} for seed {seed}")
    return records


def check_training_source():
    """Require a new compatibility review after changes to the Stage 0 implementation."""
    folder = Path(training.__file__).parent
    digests = {name: hashlib.sha256((folder / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
               for name in ("training.py", "model.py", "blocks.py", "inputs.py")}
    if run.fingerprint(digests) != "6b201c56733f71e40ae6b71b391d0f513e20112fc81dcd08257c951a9f319209":
        raise ValueError("Stage 0 source changed. Recheck compatibility before reusing 1334776.")


def folds(data, seed):
    """Split only training rows. Even early stopping excludes the predicted groups."""
    train = np.asarray(data.indices["train"])
    _, groups = np.unique(data.groups, return_inverse=True)
    assignment = logit_correction.fold_of_rows(groups, train, n_folds=5, seed=seed)
    for k in range(5):
        held = train[assignment == k]
        fit, stop = logit_correction.stopping_split(
            groups, train[assignment != k], fraction=0.1, seed=seed + k
        )
        parts = [set(groups[ix]) for ix in (fit, stop, held)]
        if any(not part for part in parts) or sum(map(len, parts)) != len(set.union(*parts)):
            raise ValueError("Missing or overlapping fold groups")
        yield dict(train=fit.tolist(), val=stop.tolist(), held=held.tolist())


class Constant(torch.nn.Module):
    """One additive logit per class, shared across every sequence."""
    arm = "constant"

    def __init__(self):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(3))

    def forward(self, base):
        return base + self.bias


class Comparison(training.Trial):
    def forward(self, model, ids, split, *args, **kwargs):
        if isinstance(model, Constant):
            base = torch.stack([self.anchor_cache[i] for i in ids]).to(self.device)
            return model(base), [[] for _ in ids]
        return super().forward(model, ids, split, *args, **kwargs)


def fit_one(trial, model, folder, name, identity, dependencies, split, resume):
    """Resume only the same fit, including the exact logits supplied for training."""
    path = folder / f"{name}.json"
    weights = folder / f"{name}.pt"
    signature = run.fingerprint([identity, name, dependencies, split])
    if path.exists():
        record = json.loads(path.read_text())
        if (not resume or record["signature"] != signature or record["arm"] != name
                or record["identity"] != identity or record["dependencies"] != dependencies
                or record["split"] != split
                or inputs.digest(weights) != record["weights_sha256"]
                or record["result_hash"] != run.fingerprint(record["result"])):
            raise ValueError(f"Existing or incompatible comparison in {path}")
        return record
    if weights.exists():
        raise FileExistsError(weights)
    meta = trial.fit(model, folder / f"{name}.checkpoint.pt", signature, resume)
    result = trial.evaluate(model, split)
    if model.arm in ("T3", "T4"):
        disabled = trial.evaluate(model, split, force=True)
        torch.testing.assert_close(torch.tensor(disabled["predictions"]),
                                   torch.stack([trial.anchor_cache[i] for i in result["rows"]]))
        result["forced_null"] = disabled["predictions"]
        result["forced_null_score"] = disabled["score"]
        result["all_null"] = all(not t[3] for row in result["routes"] for t in row)
    with weights.open("xb") as handle:
        torch.save(model.state_dict(), handle)
    record = dict(meta, identity=identity, arm=name, split=split, signature=signature,
                  dependencies=dependencies, weights_sha256=inputs.digest(weights),
                  result=result, result_hash=run.fingerprint(result))
    run.save(path, record)
    return record


def cross_fit(data, cfg, device, folder, identity, resume):
    """Save fold membership and every held-out training prediction by row ID."""
    logits = {}
    for k, indices in enumerate(folds(data, cfg.seed)):
        trial = training.Trial(replace(data, indices=indices), cfg, device)
        record = fit_one(trial, trial.build("T0"), folder, f"fold{k}", identity,
                         indices, "held", resume)
        result = record["result"]
        values = torch.tensor(result["predictions"])
        if (result["rows"] != indices["held"] or logits.keys() & set(result["rows"])
                or values.shape != (len(indices["held"]), 3) or not torch.isfinite(values).all()):
            raise ValueError("Invalid held-out predictions")
        logits.update(zip(result["rows"], values.unbind()))
    if set(logits) != set(data.indices["train"]):
        raise ValueError("Incomplete out-of-fold predictions")
    return logits


def compare_seed(data, cfg, device, primary, resume=False):
    """Read the primary T0 once. Only training logits differ between the two modes."""
    data.check(strict=False)  # Preserve the benchmark's supplied outer split.
    trial = Comparison(data, cfg, device)
    seed = f"seed{cfg.seed}"
    original = primary / seed
    check_training_source()
    reference = primary_records(primary, cfg.seed)["T0"]
    previous = reference["identity"]
    settings = asdict(cfg)
    # Earlier Stage 0 records predate these two RegBN-only switches.
    old = {"mina_regbn": False, "regbn_update": "mina", **previous["settings"]}
    if (cfg.anchor != "P" or cfg.shuffle != "positions" or cfg.policy != "P1"
            or cfg.randomized or data.task != "classification" or data.outputs != 3
            or previous["case"] != CASE or reference["split"] != "val" or old != settings
            or previous["inputs"] != data.evidence or previous["widths"] != trial.widths
            or previous["task"] != data.task or previous["outputs"] != data.outputs
            or previous["cohort"] != run.fingerprint([data.indices, data.groups, data.labels])):
        raise ValueError("Incompatible primary anchor or cohort")
    anchor, ref = run.load_fit(original, "T0", previous, trial)
    anchor.requires_grad_(False)
    val = trial.evaluate(anchor, "val")
    if any(val[k] != ref["result"][k] for k in ("rows", "truth", "groups")):
        raise ValueError("Anchor validation rows differ")
    torch.testing.assert_close(torch.tensor(val["predictions"]),
                               torch.tensor(ref["result"]["predictions"]), atol=1e-5, rtol=1e-5)
    if val["score"] != ref["result"]["score"]:
        raise ValueError("Anchor validation score differs")
    identity = dict(previous, settings=settings, primary_source=previous["source"],
                    source=run.source(), controls=inputs.digest(__file__),
                    numpy=np.__version__, torch=str(torch.__version__))
    folder = primary / "anchor-controls" / seed
    folder.mkdir(parents=True, exist_ok=True)
    baseline = dict(identity=identity, arm="T0", split="val", result=val,
                    weights_sha256=ref["weights_sha256"], primary_records=ARCHIVE[cfg.seed])
    path = folder / "T0.json"
    if path.exists():
        if not resume or json.loads(path.read_text()) != baseline:
            raise ValueError("Existing or incompatible anchor comparison")
    else:
        run.save(path, baseline)
    validation = dict(zip(val["rows"], torch.tensor(val["predictions"]).unbind()))
    trial.cache_anchor(anchor, "train")
    direct = trial.anchor_cache
    held = cross_fit(data, cfg, device, folder, identity, resume)
    for mode, scores in zip(MODES, (direct, held)):
        trial.anchor_cache = {**scores, **validation}
        dependencies = dict(T0=baseline["weights_sha256"], mode=mode,
                            logits=run.fingerprint([scores[i].tolist() for i in data.indices["train"]]))
        for arm in NEW[mode]:
            # Trial.build resets the seed used by the corresponding archived model.
            net = Constant().to(device) if arm == "constant" else trial.build(arm)
            fit_one(trial, net, folder, f"{mode}-{arm}", identity, dependencies, "val", resume)


def read_controls(primary):
    """Require all three matched seeds and the same final T0 in each pair."""
    names = [f"{mode}-{a}" for mode in MODES for a in NEW[mode]]
    panel = report.read_panel(primary / "anchor-controls", ["T0", *names])
    for arm in REUSED:
        panel[f"in-sample-{arm}"] = []
    for seed, base in enumerate(panel["T0"]):
        records = primary_records(primary, seed)
        original = records["T0"]
        if (ARCHIVE[seed] != base["primary_records"]
                or original["weights_sha256"] != base["weights_sha256"]
                or base["identity"]["primary_source"] != original["identity"]["source"]
                or any(original["result"][k] != base["result"][k] for k in ("rows", "groups", "truth"))
                or original["identity"]["case"] != CASE
                or original["identity"]["settings"]["seed"] != seed):
            raise ValueError("Primary T0 record changed")
        np.testing.assert_allclose(base["result"]["predictions"], original["result"]["predictions"],
                                   atol=1e-5, rtol=1e-5)
        for arm in REUSED:
            panel[f"in-sample-{arm}"].append(records[arm])
        for mode in MODES:
            reference = panel[f"{mode}-constant"][seed]["dependencies"]
            if reference["T0"] != base["weights_sha256"] or reference["mode"] != mode:
                raise ValueError("Wrong anchor or training mode")
            for arm in NEW[mode]:
                fit = panel[f"{mode}-{arm}"][seed]
                if fit["dependencies"] != reference or run.fingerprint(fit["result"]) != fit["result_hash"]:
                    raise ValueError("Mismatched correction evidence")
    return panel


def pairs():
    for arm in ARMS:
        yield f"out-of-fold-{arm}", f"in-sample-{arm}"
    for mode in MODES:
        yield f"{mode}-constant", "T0"
        for arm in ARMS[1:]:
            yield f"{mode}-{arm}", f"{mode}-constant"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, required=True, help="Stage 0 ecoli-protein/P1 folder")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True, choices=range(3))
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    with ExitStack() as stack:
        cohort = inputs.coding(stack, args.cache, *run.CASES[CASE][:2])
        compare_seed(cohort, run.settings_for(CASE, args.seed), args.device, args.primary, args.resume)
