"""Human half-life routing. The historical test split is never a router input."""
from dataclasses import asdict
import json

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.stats import rankdata, spearmanr
from torch import nn

from . import region_experiment as region, region_training as study, run_identity, train

PATHS = ("RNA", "concatenation", "attention", "protein")
SPECS = tuple(next(s for s in study.fit_panel(panel_scope="focused")
                   if s.method == method and s.grid == "native" and s.mask != "permuted")
              for method in ("rna_only", "concat_mask", "attention_cds", "protein_only"))
PRED = ("RNA percentile", "protein percentile", "disagreement")
BIO = ("3′ UTR fraction", "3′ UTR GC")
PANELS = {"disagreement": PRED[2:], "percentiles": PRED[:2], "prediction": PRED,
          "fraction": PRED + BIO[:1], "composition": PRED + BIO[1:],
          "biological": PRED + BIO, "permuted": PRED + BIO,
          "GC3": PRED + ("GC3",), "coding": PRED + ("CDS fraction", BIO[1])}


def cohort_from_cache(data, panel):
    frame, source = region.load_local_frame("rnahl-human", data)
    mapping, provenance = region.load_local_homology_map(data, "human")
    source = dict(source, homology_map_sha256=provenance["sha256"])
    cohort = region.prepare_cohort(frame, "rnahl-human", grouping="homology",
                                   homology_map=mapping, unmapped_gene_policy="gene", source=source)
    return cohort, study.read_preparation(panel / "preparation.json", cohort)


def biology(seq, layout):
    """Compute features on the recorded transcript coordinates before any pooling."""
    seq = seq.upper().replace("U", "T")
    if len(seq) != layout.sequence_length or set(seq) - set("ACGT"):
        raise ValueError("Transcript length or alphabet differs")
    tail = seq[layout.cds_end:]
    thirds = seq[layout.cds_start+2:layout.residue_end:3]

    def gc(s):
        return (s.count("C") + s.count("G")) / len(s) if s else np.nan

    return {BIO[0]: len(tail)/len(seq), BIO[1]: gc(tail), "GC3": gc(thirds),
            "CDS fraction": (layout.cds_end-layout.cds_start)/len(seq)}


def partitions(prep, split_seed=42):
    """Use the trainer's test slot exclusively for excluded rows or validation."""
    groups = np.asarray(prep["cohort"]["groups"])
    outer = prep["positions"]
    pool = np.asarray(outer["train"])
    if (sorted(sum(outer.values(), [])) != list(range(len(groups))) or
            sum(len(set(groups[x])) for x in outer.values()) != len(set(groups))):
        raise ValueError("Outer rows or groups overlap or are missing")
    rng = np.random.default_rng(split_seed)
    folds = np.array_split(rng.permutation(np.unique(groups[pool])), 5)
    result = {}
    for i, label in enumerate(["fold0", "fold1", "fold2", "fold3", "fold4", "validation"]):
        held = np.isin(groups[pool], folds[i]) if i < 5 else np.zeros(len(pool), bool)
        available = pool[~held]
        candidates = rng.permutation(np.unique(groups[available]))
        inner = np.isin(groups[available], candidates[:max(1, len(candidates)//10)])
        positions = dict(train=available[~inner].tolist(), val=available[inner].tolist(),
                         test=pool[held].tolist() if i < 5 else outer["val"])
        if any(len(rows) < 2 for rows in positions.values()):
            raise ValueError("Insufficient groups for five folds and internal stopping")
        record = dict(parent=prep["sha256"], cohort=prep["cohort"], split_seed=split_seed,
                      purpose=label, positions=positions)
        result[label] = dict(record, sha256=region._digest(record))
    return result


def generate_base(cohort, prep, cache, output, seed, device, producer, config, settings):
    """Run four Step 6 heads for each split with checked caches and checkpoint recovery."""
    study.validate_preparation(cohort, prep)
    parts = partitions(prep)
    if config.seed != seed or seed not in (0, 1, 2):
        raise ValueError("Unexpected seed")
    plans = region.plan_chunks(cohort, window_lengths={"rnafm": 1022, "esm2_8m": 1022})
    with region.open_token_caches(plans, cache, mode="read", chunk_size=256, dtype=np.float16) as caches:
        records = {k: run_identity.cache_record(c.cache_dir) for k, c in caches.caches.items()}
        for name, split in parts.items():
            for spec in SPECS:
                streams = study.RegionStreams(cohort, caches, split, spec)
                # The public Step 6 entry point requires all cohort rows. Here the
                # inner splits intentionally exclude the entire outer test set.
                loaders = study._make_loaders(streams, config)
                study.validate_loaders(streams, config, loaders)
                size = study.half_life_slice_size(spec)
                identity = study._make_identity(
                    streams, config, settings, {k: records[k] for k in study.required_encoders(spec)},
                    batch_slice_size=size)
                run_identity.validate_loaders(identity, loaders)
                train.run(streams, spec.method, config, device, output / name / spec.key,
                          require_predictions=True, builder=study.build_model, loaders=loaders,
                          tag=f"seed{seed}", run_identity=identity, producer=producer,
                          settings=settings, batch_slice_size=size)


def base_paths(parts, output, seed):
    return {(name, spec): output / name / spec.key / f"seed{seed}.json"
            for name in parts for spec in SPECS}


def predictions(cohort, prep, output, config, settings):
    """Reassemble by cohort position, refusing mixed splits, seeds and methods."""
    parts = partitions(prep)
    panel = np.full((len(cohort.frame), 4), np.nan)
    paths = base_paths(parts, output, config.seed)
    for (name, spec), path in paths.items():
        result = study.read_fit(path, preparation=parts[name])
        identity = result.extra_fields["identity"]
        idx = parts[name]["positions"]["test"]
        if (result.config != asdict(config) or identity["inputs"]["spec"] != asdict(spec)
                or identity["model"]["settings"] != settings
                or not np.array_equal(result.test_truth, cohort.labels[idx, 0].astype(np.float32))):
            raise ValueError(f"Incompatible routing evidence in {path}")
        panel[idx, SPECS.index(spec)] = result.test_prediction
    pos = prep["positions"]
    if not np.isnan(panel[pos["test"]]).all() or not np.isfinite(panel[pos["train"]+pos["val"]]).all():
        raise ValueError("Incomplete folds or unexpected historical test access")
    return panel


def percentile(reference, query):
    """Empirical percentile with half credit for ties."""
    ref = np.sort(reference)
    if not len(ref) or not np.isfinite(ref).all() or not np.isfinite(query).all():
        raise ValueError("Expected finite predictions and a nonempty reference")
    return (np.searchsorted(ref, query) + np.searchsorted(ref, query, side="right")) / (2*len(ref))


def percentiles(train_values, groups, validation):
    # Remove every row of this homology group from its own empirical distribution.
    p = percentile(train_values, train_values)
    _, group = np.unique(groups, return_inverse=True)
    if len(group) != len(p) or group.max() == 0:
        raise ValueError("Expected multiple matched training groups")
    order = np.argsort(group)
    for idx in np.split(order, np.flatnonzero(np.diff(group[order])) + 1):
        v = train_values[idx]
        p[idx] = (len(p)*p[idx] - len(idx)*percentile(v, v)) / (len(p)-len(idx))
    return np.r_[p, percentile(train_values, validation)]


def inputs(cohort, prep, panel):
    tr, val = (np.asarray(prep["positions"][k]) for k in ("train", "val"))
    idx = np.r_[tr, val]
    frame = pd.DataFrame([biology(cohort.frame.sequence.iloc[i], cohort.layouts[i]) for i in idx],
                         index=idx)
    frame[BIO[1]] = frame[BIO[1]].fillna(frame.loc[tr, BIO[1]].median())
    for label, col in zip(PRED, (0, 3)):
        frame[label] = percentiles(panel[tr, col], cohort.groups[tr], panel[val, col])
    frame[PRED[2]] = (frame[PRED[0]] - frame[PRED[1]]).abs()
    if not np.isfinite(frame.values).all():
        raise ValueError("Missing feature after training-only imputation")
    return frame


def route(scores, paths, objective):
    if objective == "blend":
        weights = scores.softmax(dim=1)
    else:
        if objective in ("gain", "rank"):
            scores = torch.cat([torch.zeros_like(scores[:, :1]), scores], dim=1)
        elif objective != "winner":
            raise ValueError(objective)
        weights = nn.functional.one_hot(scores.argmax(1), paths.shape[1]).to(paths.dtype)
    return (weights*paths).sum(1), weights


def targets(paths, y):
    error = (paths - y[:, None]).square()
    return error[:, :1] - error[:, 1:], error.argmin(1)


def rank_gains(paths, y):
    """Rank the excluded-fold predictions and targets within training only."""
    p = rankdata(paths.detach().cpu().numpy(), axis=0)
    t = rankdata(y.detach().cpu().numpy())
    error = np.abs(p-t[:, None])/len(t)
    return paths.new_tensor(error[:, :1] - error[:, 1:])


def objective_loss(scores, paths, y, objective, rank_target=None):
    if objective == "rank":
        return (scores-rank_target).square().sum(1).mean()
    gain, winner = targets(paths, y)
    if objective == "winner":
        return nn.functional.cross_entropy(scores, winner)
    if objective == "gain":
        return (scores-gain).square().sum(1).mean()
    prediction, _ = route(scores, paths, objective)
    return nn.functional.mse_loss(prediction, y)


def network(width, count, objective, hidden):
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(),
                         nn.Linear(hidden, count - int(objective in ("gain", "rank"))))


def fit_router(x, paths, y_train, objective, seed, *, hidden, steps, lr):
    """Fit on the training prefix only. Validation targets never enter this routine."""
    n = len(y_train)
    rank_target = rank_gains(paths[:n], y_train) if objective == "rank" else None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = network(x.shape[1], paths.shape[1], objective, hidden)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for _ in range(steps):
            optimizer.zero_grad()
            loss = objective_loss(model(x[:n]), paths[:n], y_train, objective, rank_target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Invalid routing loss")
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            pred, weights = route(model(x[n:]), paths[n:], objective)
    return pred.tolist(), weights.tolist(), {k: v.tolist() for k, v in model.state_dict().items()}


def permute(frame, seed):
    """Shuffle both biological features together inside each disagreement fifth."""
    copy = frame.copy()
    rng = np.random.default_rng(seed)
    for _, subset in frame.groupby(pd.qcut(frame[PRED[2]], 5, duplicates="drop"), observed=True):
        copy.loc[subset.index, list(BIO)] = subset.loc[rng.permutation(subset.index), list(BIO)].values
    return copy


def controls(train_paths, y, val_paths):
    """Compare against constant convex weights and linear stacking with an intercept."""
    solution = minimize(lambda w: np.mean((train_paths @ w-y)**2), np.ones(3)/3,
                        bounds=[(0, 1)]*3, constraints=dict(type="eq", fun=lambda w: w.sum()-1))
    if not solution.success:
        raise RuntimeError(solution.message)
    beta = np.linalg.lstsq(np.c_[train_paths, np.ones(len(y))], y, rcond=None)[0]
    return {"constant blend": (val_paths @ solution.x).tolist(),
            "linear stacking": (np.c_[val_paths, np.ones(len(val_paths))] @ beta).tolist()}


def compare(frame, panel, y_train, n, seed, settings):
    """Use one bank of frozen predictions for every router and control."""
    paths = panel[frame.index, :3]
    if len(y_train) != n or not np.isfinite(paths).all():
        raise ValueError("Check out-of-fold coverage")
    predictions = dict(zip(PATHS[:3], paths[n:].T.tolist()))
    predictions.update(controls(paths[:n], y_train, paths[n:]))
    # Does adding biology to a linear predictor already capture the benefit?
    design = np.c_[paths, frame[list(BIO)].values, np.ones(len(paths))]
    coef = np.linalg.lstsq(design[:n], y_train, rcond=None)[0]
    predictions["stacking with UTR features"] = (design[n:] @ coef).tolist()
    details = {}
    for key, columns in PANELS.items():
        features = frame
        if key == "permuted":
            features = pd.concat([permute(frame.iloc[:n], seed), permute(frame.iloc[n:], seed+1)])
        x = torch.tensor(features[list(columns)].values, dtype=torch.float32)
        methods = [("gain", 3)]
        if key == "biological":
            methods.extend([("gain", 2), ("winner", 3), ("blend", 3), ("rank", 3)])
        for objective, count in methods:
            name = f"{key}/{objective}/{count}"
            prediction, weights, state = fit_router(
                x, torch.tensor(paths[:, :count], dtype=torch.float32),
                torch.tensor(y_train, dtype=torch.float32), objective, seed, **settings)
            predictions[name] = prediction
            details[name] = dict(weights=weights, state=state)
    assigned = np.argmax(details["biological/gain/3"]["weights"], axis=1)
    random = np.random.default_rng(seed).permutation(assigned)
    predictions["matched random"] = paths[n+np.arange(len(random)), random].tolist()
    return dict(predictions=predictions, routers=details)




def saved_reference(panel, prep):
    rows = []
    for label, spec in zip(PATHS, SPECS):
        for seed in range(3):
            result = study.read_fit(panel / "fits" / spec.key / f"seed{seed}.json", preparation=prep)
            rho = spearmanr(result.test_truth, result.test_prediction).statistic
            # These legacy fits predate the optional Mamba hyperparameter field.
            saved_spec = study.FitSpec(**result.extra_fields["identity"]["inputs"]["spec"])
            if (result.config["seed"] != seed or saved_spec != spec
                    or not np.isclose(rho, result.test_score)):
                raise ValueError(f"Check {label} seed {seed}")
            rows.append((label, seed, rho))
    return pd.DataFrame(rows, columns=["Fixed predictor", "Seed", "Historical test Spearman"])


def report_path(output, seed):
    return output / f"validation-seed{seed}.json"


def router_report(output, cohort, prep, config, settings, router_settings, *, fit=False):
    """Save or read validation evidence bound to all 24 parent fit records."""
    path = report_path(output, config.seed)
    if not fit and not path.exists():
        return None
    parents = base_paths(partitions(prep), output, config.seed)
    keys = {f.relative_to(output).as_posix(): study.tokens_sha(f) for f in parents.values()}
    identity = dict(preparation=prep["sha256"], config=asdict(config), base=settings,
                    router=router_settings, parents=keys, code=study.tokens_sha(__file__))
    if path.exists():
        data = json.loads(path.read_bytes())
        if data.pop("sha256") != region._digest(data) or data["identity"] != identity:
            raise ValueError(f"Validation evidence changed or settings do not match {path}")
        return data["result"]
    panel = predictions(cohort, prep, output, config, settings)
    frame = inputs(cohort, prep, panel)
    tr = prep["positions"]["train"]
    result = compare(frame, panel, cohort.labels[tr, 0], len(tr), config.seed, router_settings)
    data = dict(identity=identity, result=result, producer=run_identity.producer_record(device="cpu"))
    region._publish_once(path, dict(data, sha256=region._digest(data)))
    return result


def scores(reports, y):
    return pd.DataFrame({seed: {name: spearmanr(y, p).statistic
                                for name, p in report["predictions"].items()}
                         for seed, report in reports.items()})


def paired(reports, y, groups, comparisons, draws, seed=42):
    """Recompute Spearman for each paired group draw, averaging across fitted seeds."""
    if set(reports) != {0, 1, 2} or len(groups) != len(y):
        raise ValueError("Need all three matched seeds and groups")
    rng = np.random.default_rng(seed)
    _, ids = np.unique(groups, return_inverse=True)
    members = np.split(np.argsort(ids), np.cumsum(np.bincount(ids))[:-1])
    names = sorted(set(k for pair in comparisons for k in pair))
    matrix = np.asarray([[reports[s]["predictions"][k] for s in range(3)] for k in names])

    def differences(idx):
        ranks = rankdata(matrix[:, :, idx], axis=-1)
        ranks -= ranks.mean(-1, keepdims=True)
        target = rankdata(y[idx])
        target -= target.mean()
        corr = (ranks @ target) / (np.linalg.norm(ranks, axis=-1)*np.linalg.norm(target))
        return np.array([corr[names.index(a)]-corr[names.index(b)] for a, b in comparisons])

    delta = differences(np.arange(len(y)))
    samples = []
    for _ in range(draws):
        idx = np.concatenate([members[i] for i in rng.integers(len(members), size=len(members))])
        samples.append(differences(idx).mean(1))
    if not np.isfinite(samples).all():
        raise ValueError("Undefined rank correlation in bootstrap")
    low, high = np.percentile(samples, [2.5, 97.5], axis=0)
    return pd.DataFrame(dict(comparison=[f"{a} − {b}" for a, b in comparisons],
                             mean=delta.mean(1), sd=delta.std(1, ddof=1),
                             minimum=delta.min(1), maximum=delta.max(1), low=low, high=high))



def diagnostics(result, truth, primary, seed):
    weights = np.asarray(result["routers"][primary]["weights"])
    if weights.shape != (len(truth), 3) or not np.isin(weights, [0, 1]).all() or not (weights.sum(1) == 1).all():
        raise ValueError("Expected exactly one path for each validation row")
    fixed = np.stack([result["predictions"][name] for name in PATHS[:3]], axis=1)
    selected = np.asarray(result["predictions"][primary])
    if not np.allclose(selected, (weights*fixed).sum(1)):
        raise ValueError("Recorded choices and routed predictions disagree")
    target = rankdata(truth)
    gain = abs(rankdata(fixed[:, 1])-target) - abs(rankdata(selected)-target)
    rows = []
    for i, name in enumerate(PATHS[:3]):
        subset = gain[weights[:, i] == 1]
        rows.append(dict(seed=seed, path=name, count=len(subset), fraction=len(subset)/len(truth),
                         closer=int(sum(subset > 0)), farther=int(sum(subset < 0)),
                         unchanged=int(sum(subset == 0))))
    return pd.DataFrame(rows)
