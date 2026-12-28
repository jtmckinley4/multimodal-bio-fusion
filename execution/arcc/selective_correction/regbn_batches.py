"""Validation-only final batch diagnostics for grouped stability R2, seed 0."""

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata, spearmanr

from . import run
from shared_code import datasets
from shared_code.fusion.selective import flat_regbn, redundancy, training


def matched_fits(root, cfg):
    """Keep the seed 0 pilot separate from the three-seed Part 6 decision."""
    fits = {}
    for update in ("mina", "github"):
        setting = replace(cfg, regbn_update=update)
        path = root / setting.result_folder / "seed0/R2.json"
        if not path.is_file():
            continue
        fit = json.loads(path.read_bytes())
        identity = fit["identity"]
        if (fit["arm"] != "R2" or fit["split"] != "val" or identity["case"] != "stability"
                or identity["settings"] != vars(setting) or cfg.seed or cfg.anchor != "R"
                or not cfg.mina_regbn or cfg.batch != 32
                or (update == "github" and identity["update_revision"] != redundancy.REVISION)):
            raise ValueError(f"Incompatible R2 validation record: {path}")
        fits[update] = fit
    if len(fits) == 2:
        a, b = fits.values()
        expected = dict(a["identity"], settings=dict(a["identity"]["settings"], regbn_update="github"),
                        update_revision=redundancy.REVISION)
        if expected != b["identity"] or any(a["result"][k] != b["result"][k]
                                            for k in ("rows", "truth", "groups")):
            raise ValueError("Different sources, inputs, settings or validation rows")
    return fits


def saved_runs(path, fit):
    """The historical perturbations replace the entire map, including its history."""
    doc = json.loads(path.read_bytes())
    rows = doc["runs"]
    if (doc["split"] != "val" or doc["seed"] != 0 or doc["weights"] != fit["weights_sha256"]
            or doc["cohort"] != fit["identity"]["cohort"] or doc["n"] != len(fit["result"]["rows"])
            or doc["selected_epoch"] != fit["best_epoch"] + 1 or doc["R2_Newton"] != fit["result"]["score"]
            or [x["kind"] for x in rows] != ["saved", "rebuild12", "zero"] + ["replace1"]*12
            + ["sample12", "sample32"]*24):
        raise ValueError("Incomplete or mismatched historical batch analysis")
    for a, b in zip(rows[15::2], rows[16::2]):
        if len(b["train_ids"]) != 32 or b["train_ids"][:12] != a["train_ids"]:
            raise ValueError("Unmatched 12/32 batches")
    if any(not math.isfinite(row["spearman"]) or not math.isfinite(row["local_rank_shift"])
           or any(not 0 <= err <= 1e-5 for err in row["norm_errors"].values()) for row in rows):
        raise ValueError("Invalid saved predictions or projection checks")
    return rows


def exact_cohort(data, fit, csv):
    """Restore round-trip CSV precision only when the full fingerprint confirms it."""
    identity = fit["identity"]
    if run.fingerprint([data.indices, data.groups, data.labels]) != identity["cohort"]:
        index = datasets.blf_benchmark_rows("mrna_stability").index
        labels = pd.read_csv(csv, float_precision="round_trip").loc[index, "Value"].to_numpy()
        if not np.array_equal(labels.astype("float32"), np.asarray(data.labels, dtype="float32")):
            raise ValueError("Training labels differ")
        data = replace(data, labels=labels.tolist())
    ids = data.indices["val"]
    r = fit["result"]
    if (run.fingerprint([data.indices, data.groups, data.labels]) != identity["cohort"]
            or identity["inputs"] != data.evidence or r["rows"] != ids
            or r["truth"] != [data.labels[i] for i in ids] or r["groups"] != [data.groups[i] for i in ids]
            or set(data.indices["train"]).intersection(ids)):
        raise ValueError("Cohort, embeddings or validation rows differ from R2")
    return data


def final_ids(fit, train):
    # training.batches uses the zero-based epoch plus the training seed.
    ids = list(training.batches(train, 32, fit["best_epoch"]))[-1]
    if len(ids) != 12:
        raise ValueError("Expected the grouped stability tail of 12")
    return ids


def variants(train, tails, last):
    """Pair the same alternative batches across updates even if the best epochs differ."""
    exclude = set().union(*tails)
    pool = [i for i in train if i not in exclude]
    draws = np.random.default_rng(42).choice(pool, (24, 32), replace=False).tolist()
    for i, donor in enumerate(draws[0][:12]):
        yield "replace1", last[:i] + [donor] + last[i+1:]
    for batch in draws:
        yield "sample12", batch[:12]
        yield "sample32", batch


def current_weights(fit, state, steps):
    """Recover the two final batch weights at the selected checkpoint."""
    epoch = fit["best_epoch"]
    cfg = fit["identity"]["settings"]
    # Replay the learning rate schedule before the selected epoch, without optimizer steps.
    lr = cfg["lr"]
    if cfg["regbn_update"] == "mina":
        opt = torch.optim.SGD([torch.zeros(())], lr=lr)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", patience=5)
        for row in fit["history"][:epoch]:
            schedule.step(row["validation"])
        lr = opt.param_groups[0]["lr"]
    weights = {}
    for s in ("D", "P"):
        prefix = f"filters.{s}."
        t = int(state[prefix+"updates"])
        if t != (epoch+1)*steps:
            raise ValueError("Projection update count differs from the selected epoch")
        m, v = state[prefix+"moments"].tolist()
        if cfg["regbn_update"] == "github":
            weights[s] = .02*(m/(1-.9**(epoch+1))) / (math.sqrt(v/(1-.99**(epoch+1)))+1e-8)
        else:
            weights[s] = 1-lr*(m/(1-.9**t)) / math.sqrt(v/(1-.99**t)+1e-8)
        if not 0 <= weights[s] <= 1:
            raise ValueError("Invalid projection weight")
    return weights


def batch_map(data, ids, cfg, device, recorded=None):
    rows = [data.row(i) for i in ids]

    def features(s):
        return flat_regbn.normalized(redundancy.fixed_grid(rows, s, cfg.grid[s]).to(device))

    g = features("R")
    factors = {}
    for s in ("D", "P"):
        check = {}
        factors[s], penalty, _ = flat_regbn.solve(g, features(s), diagnostics=check)
        training.verify_projection(check, s)
        if recorded and not math.isclose(penalty, recorded[s][-1]["penalty"], rel_tol=1e-5, abs_tol=1e-8):
            raise ValueError(f"{s} final penalty does not reproduce")
    return g, factors


def saved_shifts(data, state, cfg, raw, device):
    """Apply the full history in training-row tiles, retaining even tiny nonzero weights."""
    train = data.indices["train"]
    coeff = {s: state[f"filters.{s}.coeff"] for s in ("D", "P")}
    if any(len(b) != len(train) for b in coeff.values()):
        raise ValueError("Unexpected training basis")
    shifts = {s: torch.zeros(len(raw), b.shape[1]) for s, b in coeff.items()}
    for start in range(0, len(train), 256):
        tile = slice(start, start+256)
        active = torch.stack([b[tile].abs().amax(1) for b in coeff.values()]).amax(0).nonzero().flatten()
        if not len(active):
            continue
        rows = [data.row(train[start+i]) for i in active.tolist()]
        basis = flat_regbn.normalized(redundancy.fixed_grid(rows, "R", cfg.grid["R"]).to(device))
        maps = {s: b[tile][active].to(device) for s, b in coeff.items()}
        for j in range(0, len(raw), 256):
            part = slice(j, j+256)
            scores = raw[part].to(device) @ basis.T
            for s, b in maps.items():
                shifts[s][part].add_((scores @ b).cpu())
    return shifts

def perturb(saved, raw, original, alternative, weights):
    """Keep all earlier contributions and the observed last-step weight fixed."""
    old_g, old_b = original
    new_g, new_b = alternative
    old_scores, new_scores = raw @ old_g.T, raw @ new_g.T
    return {s: saved[s] + weights[s]*(new_scores @ new_b[s] - old_scores @ old_b[s])
            for s in saved}


@torch.no_grad()
def replay(data, fit, state, cfg, tails, device):
    """Score only saved validation rows with one frozen head. Return in-memory measurements."""
    identity = fit["identity"]
    last = final_ids(fit, data.indices["train"])
    steps = math.ceil(len(data.indices["train"])/cfg.batch)
    epoch = fit["best_epoch"]
    for i, row in enumerate(fit["history"][:epoch+1]):
        training.verify_epoch("R2", i, row, steps)
    weights = current_weights(fit, state, steps)
    recorded = fit["history"][epoch]["regbn_penalty_checks"]
    original = batch_map(data, last, cfg, device, recorded)
    widths = {s: x.size(1) for s, x in data.row(last[0]).items()}
    if widths != identity["widths"]:
        raise ValueError("Encoder dimensions differ")
    with torch.random.fork_rng(devices=[]):
        head = redundancy.Predictor(widths, data.outputs, True)
    head.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("predict.")}, strict=True)
    head.eval().to(device)
    result = fit["result"]
    batches = list(training.batches(result["rows"], cfg.batch))
    raw = torch.empty(len(result["rows"]), cfg.grid["R"]*widths["R"])
    for j, ids in enumerate(batches):
        rows = [data.row(i) for i in ids]
        raw[j*cfg.batch:(j+1)*cfg.batch] = redundancy.fixed_grid(rows, "R", cfg.grid["R"]).flatten(1)
    saved = saved_shifts(data, state, cfg, raw, device)

    def predict(alternative=None):
        predictions = []
        for j, ids in enumerate(batches):
            part = slice(j*cfg.batch, (j+1)*cfg.batch)
            shifts = {s: v[part].to(device) for s, v in saved.items()}
            if alternative is not None:
                shifts = perturb(shifts, raw[part].to(device), original, alternative, weights)
            rows = [{s: v.to(device) for s, v in data.row(i).items()} for i in ids]
            for s, v in shifts.items():
                for row, change in zip(rows, v.reshape(len(ids), widths[s], -1)):
                    row[s] = row[s] - change.T[:len(row[s])]
            predictions.append(head(rows).flatten().cpu())
        return torch.cat(predictions).numpy()

    baseline = predict()
    reference = np.asarray(result["predictions"]).ravel()
    score = training.score(data.task, result["truth"], baseline)
    if (not np.isfinite(baseline).all() or np.max(abs(reference-baseline)) >= .001
            or not abs(score-result["score"]) < .0001
            or not spearmanr(reference, baseline).statistic > .99999):
        raise ValueError("Local replay does not reproduce saved R2 predictions")
    records = []
    for kind, ids in variants(data.indices["train"], tails, last):
        pred = predict(batch_map(data, ids, cfg, device))
        value = training.score(data.task, result["truth"], pred)
        if not np.isfinite(pred).all() or not np.isfinite(value):
            raise ValueError("Invalid perturbed predictions")
        records.append(dict(kind=kind, train_ids=ids, spearman=value, change=value-score,
                            local_rank_shift=float(abs(rankdata(pred)-rankdata(baseline)).mean())))
    return weights, score, records


def summarize(rows):
    """Describe variation across batches, not uncertainty across model seeds."""
    table = []
    for kind, label in (("saved", "Saved projection"), ("rebuild12", "Final 12 alone"),
                        ("zero", "Subtraction disabled"), ("replace1", "One replaced"),
                        ("sample12", "New 12"), ("sample32", "Same 12 plus 20")):
        group = [row for row in rows if row["kind"] == kind]
        if not group:
            continue
        scores = [row["spearman"] for row in group]
        table.append({"Batch": label, "Passes": len(group), "Mean Spearman": np.mean(scores),
                      "SD": np.std(scores, ddof=1) if len(group) > 1 else None,
                      "Min": min(scores), "Max": max(scores),
                      "Mean absolute rank shift": np.mean([row["local_rank_shift"] for row in group])})
        if "change" in group[0]:
            table[-1]["Mean absolute ΔSpearman"] = np.mean([abs(row["change"]) for row in group])
        if "cosine" in group[0]:
            for s, label in (("D", "DNA"), ("P", "Protein")):
                values = [row["cosine"][s] for row in group]
                table[-1][label + " cosine"] = None if kind == "zero" else np.mean(values)
    return pd.DataFrame(table).set_index("Batch")
