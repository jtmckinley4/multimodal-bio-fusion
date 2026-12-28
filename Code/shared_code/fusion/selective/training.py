"""Validation selects weights and routing offsets. Test scoring is a separate invocation."""

import copy
import math
import os
import random
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.nn import functional as F

from ..pair_tasks import auroc
from .blocks import partition
from .model import ROUTED, Fusion, temperature
from .redundancy import Redundancy


@dataclass(frozen=True)
class Settings:
    anchor: str
    seed: int
    epochs: int
    patience: int
    lr: float
    batch: int = 32
    target: int = 32
    policy: str = "P1"
    randomized: bool = False
    dr: int = 64
    da: int = 128
    shuffle: str = "positions"
    grid: dict | None = None
    map_limit: int = 512 * 1024**2
    mina_regbn: bool = False
    regbn_update: str = "mina"
    redistribute_tail = False

    @property
    def result_folder(self):
        base = self.policy + ("-random" if self.randomized else "")
        if self.redistribute_tail:
            base += "-17-17"
        return base + ("-github-update" if self.regbn_update == "github" else "")

    def __post_init__(self):
        if self.regbn_update not in ("mina", "github") or (self.regbn_update == "github" and not self.mina_regbn):
            raise ValueError("The GitHub update requires flattened RegBN")
        if self.mina_regbn and (not self.grid or self.map_limit < 4):
            raise ValueError("Mina RegBN needs a fixed grid and a positive tile budget")
        if self.shuffle not in ("positions", "examples"):
            raise ValueError("Unknown T4 shuffle")
        if (
            min(
                self.batch,
                self.epochs,
                self.patience,
                self.target,
                self.lr,
                self.dr,
                self.da,
            )
            <= 0
        ):
            raise ValueError("Positive settings required")


@dataclass(frozen=True)
class EcoliRegBNSettings(Settings):
    """Record the changed training protocol only in the affected fit identities."""
    redistribute_tail: bool = True


def score(task, y, p):
    if task == "classification":
        return float(np.mean(np.asarray(y) == np.asarray(p).argmax(1)))
    if task == "expression":
        from sklearn.metrics import r2_score

        return float(r2_score(y, p, multioutput="uniform_average", force_finite=False))
    p = np.asarray(p).reshape(-1)
    if task == "binding":
        return float(auroc(np.asarray(y), p))
    return float(spearmanr(y, p).statistic)


def batches(ids, size, seed=None, *, redistribute_tail=False):
    order = list(ids)
    if seed is not None:
        random.Random(seed).shuffle(order)
    if redistribute_tail:
        if size != 32 or len(order) < 34 or len(order) % size != 2:
            raise ValueError("Expected a final 32+2 for E. coli RegBN")
        # Preserve the shuffled order, coverage and number of optimizer steps.
        for i in range(0, len(order) - 34, size):
            yield order[i : i + size]
        yield order[-34:-17]
        yield order[-17:]
        return
    for i in range(0, len(order), size):
        yield order[i : i + size]


def verify_projection(record, context):
    """Require agreement with the independent unit-norm solution."""
    penalty = record.get("penalty")
    reference = record.get("reference_penalty")
    norm = record.get("projection_norm")
    if not (record.get("status") == "verified"
            and all(isinstance(x, (int, float)) and math.isfinite(x)
                    for x in (penalty, reference, norm))
            and penalty > 0 and reference > 0 and abs(norm - 1) <= 1e-5
            and math.isclose(penalty, reference, rel_tol=1e-5, abs_tol=1e-8)):
        raise ValueError(f"{context}: status={record.get('status')} penalty={penalty} "
                         f"reference={reference} norm={norm}")


def verify_epoch(arm, epoch, row, steps, anchor="R"):
    """Check completed or recovered epochs before accepting their state."""
    streams = set("DRP") - {anchor} if arm in ("R2", "R3") else set()
    context = f"{arm} epoch {epoch + 1}"
    checks = row.get("regbn_penalty_checks", {})
    if set(checks) != streams:
        raise ValueError(f"{context}: missing or unexpected projection streams")
    for stream, records in checks.items():
        if len(records) != steps:
            raise ValueError(f"{context} {stream}: expected {steps} projection checks")
        for step, record in enumerate(records, 1):
            verify_projection(record, f"{context} batch {step} {stream}")
    if row.get("regbn_fallbacks") != dict.fromkeys(streams, 0):
        raise ValueError(f"{context}: unexpected fallback counts {row.get('regbn_fallbacks')}")


def donors(ids, seed):
    # One cyclic derangement moves the auxiliary streams together within this split.
    order = list(ids)
    if len(order) < 2:
        raise ValueError("Shuffle requires at least two rows")
    random.Random(seed).shuffle(order)
    return dict(zip(order, order[1:] + order[:1]))


def count_routes(rows):
    counts = defaultdict(Counter)
    for row in rows:
        for m, _, _, selected, *_ in row:
            counts[m][selected[0][0] if selected else "NULL"] += 1
    return {m: dict(v) for m, v in counts.items()}


def calibrate(margins, rate):
    """Choose the inference offset using Mina's validation quantile.

    A query declines correction when the offset reaches its best partner
    score minus its NULL score. At a 42% target with ten distinct margins,
    the fifth smallest margin gives five NULL decisions. Tied margins can
    raise the realized fraction further. No target labels enter this rule.
    """
    if not margins or not any(t.numel() for t in margins):
        raise ValueError("No routable query blocks")
    values = torch.cat(margins).float().sort().values
    if not torch.isfinite(values).all() or not 0 <= rate <= 1:
        raise ValueError("Nonfinite routing scores or invalid NULL rate")
    if rate == 0:
        return values[0] - 1.0
    return values[math.ceil(rate * len(values)) - 1]


class Trial:
    def __init__(self, data, cfg, device, annotations=None, regbn=None):
        self.data, self.cfg, self.device = data, cfg, torch.device(device)
        self.checked_regbn = cfg.redistribute_tail
        self.annotations, self.regbn = annotations or {}, regbn
        self.widths = {
            m: x.size(1) for m, x in data.row(data.indices["train"][0]).items()
        }
        self.anchor_cache = {}
        self.shuffles = {
            s: donors(ids, cfg.seed) for s, ids in data.indices.items() if len(ids) > 1
        }

    def build(self, arm):
        c = self.cfg
        torch.manual_seed(c.seed)
        if arm.startswith("R"):
            model = Redundancy(
                self.widths,
                self.data.outputs,
                arm,
                c.anchor,
                self.regbn,
                c.seed,
                c.grid,
                c.map_limit,
                cohort=self.data if c.mina_regbn else None,
                regbn_update=c.regbn_update,
            )
        else:
            model = Fusion(
                self.widths, self.data.outputs, arm, c.anchor, c.dr, c.da, c.target
            )
        return model.to(self.device)

    def load(self, ids, split, arm):
        """Load frozen vectors and locate blocks before the fusion head runs."""
        rows, spans = [], []
        for i in ids:
            x = self.data.row(i)
            if arm == "T4" and self.cfg.shuffle == "positions":
                # Mina's T4 keeps the anchor fixed and permutes positions
                # within each auxiliary stream of the same example.
                generator = torch.Generator().manual_seed(len(x[self.cfg.anchor]))
                x = {
                    m: v
                    if m == self.cfg.anchor
                    else v[torch.randperm(len(v), generator=generator)]
                    for m, v in x.items()
                }
            elif arm == "T4":
                # Separate project control. Both auxiliary streams come
                # from another example in this split, with their order intact.
                partner = self.data.row(self.shuffles[split][i])
                x = {m: v if m == self.cfg.anchor else partner[m] for m, v in x.items()}
            rows.append({m: v.detach().to(self.device) for m, v in x.items()})
            parts = {}
            for m, v in x.items():
                ann = self.annotations.get(str(i), {}).get(m)
                policy = self.cfg.policy
                if policy in ("P2", "P3"):
                    if self.data.regions is None:
                        raise ValueError(f"{policy} requires transcript coordinates")
                    if m == "R":
                        if len(self.data.texts(i)["R"]) != len(v):
                            raise ValueError(f"{policy} requires one RNA vector per nucleotide")
                        ann = {
                            "tokens": [(j, j + 1) for j in range(len(v))],
                            "cds": self.data.regions[i],
                        }
                    else:
                        policy = "P1"
                if policy == "P4":
                    if ann is None:
                        policy = "P1"
                    else:
                        step = 3 if "D" in x and m in ("D", "R") else 1
                        tokens = [(step * j, step * (j + 1)) for j in range(len(v))]
                        if len(self.data.texts(i)[m]) != len(v) * step or (
                            "tokens" in ann
                            and list(map(tuple, ann["tokens"])) != tokens
                        ):
                            raise ValueError(
                                "Motif coordinates disagree with input tokens"
                            )
                        ann = dict(ann, tokens=tokens)
                        if not isinstance(ann.get("motifs"), list):
                            raise ValueError(
                                "Each scanned stream needs a list of motif intervals"
                            )
                        if not ann["motifs"]:
                            policy = "P1"
                if policy == "P1":
                    ann = None
                parts[m] = partition(
                    len(v),
                    self.cfg.target,
                    policy=policy,
                    shuffle_seed=42 + i
                    if self.cfg.randomized and policy != "P1"
                    else None,
                    **(ann or {}),
                )
            spans.append(parts)
        return rows, spans

    @torch.no_grad()
    def cache_anchor(self, model, split):
        """Save T0 outputs by row so T2–T5 correct the same frozen predictions."""
        model.eval()
        for ids in batches(self.data.indices[split], self.cfg.batch):
            rows, _ = self.load(ids, split, "T0")
            pred, _ = model(rows)
            self.anchor_cache.update(zip(ids, pred.detach().cpu().unbind()))

    def forward(self, model, ids, split, epoch=0, step=0, force=False, logj_null=None, lr=None,
                query_norms=None):
        rows, spans = self.load(ids, split, model.arm)
        steps = math.ceil(len(self.data.indices["train"]) / self.cfg.batch)
        if model.arm.startswith("R"):
            return model(rows, epoch=epoch, steps=steps, ids=ids, lr=lr)
        base = None
        if model.arm in ("T2", "T3", "T4", "T5"):
            base = torch.stack([self.anchor_cache[i] for i in ids]).to(self.device)
        # Row-specific random routes are repeatable at evaluation, resampled during fitting.
        rng = random.Random(f"{self.cfg.seed}/{split}/{epoch}/{ids}")
        return model(
            rows,
            bases=base,
            partitions=spans,
            rng=rng,
            force_null=force,
            logj_null=logj_null,
            query_norms=query_norms,
            tau=temperature(epoch * steps + step, self.cfg.epochs * steps),
        )

    @torch.no_grad()
    def calibrate(self, model, rate=None, *, capture=None, capture_probabilities=None):
        """Estimate how often the training rule would choose NULL on validation.

        The offset is stored with the model for inference. Matching this
        overall rate does not guarantee the same route for each query.
        """
        model.eval()
        margins, null_mass = [], []
        for ids in batches(self.data.indices["val"], self.cfg.batch):
            rows, parts = self.load(ids, "val", model.arm)
            for x, spans in zip(rows, parts):
                model.transform(
                    model.normalize(x),
                    spans,
                    1.0,
                    None,
                    margins=margins,
                    null_mass=null_mass,
                )
        # Mina's default estimates the expected training rule on the validation inputs.
        if rate is None:
            probabilities = torch.cat(null_mass).tolist()
            rate = sum(probabilities) / len(probabilities)
            if capture_probabilities is not None:
                capture_probabilities.extend(probabilities)
        model.offset.copy_(calibrate(margins, rate))
        if capture is not None:
            # Keep row/block order. Only a newly selected epoch needs a CPU copy.
            capture.extend(margins)
        return rate

    @torch.no_grad()
    def evaluate(self, model, split, force=False, *, record_norms=False):
        model.eval()
        ids = self.data.indices[split]
        predictions, detail = [], []
        query_norms = [] if record_norms and not force and model.arm in ("D", "E", "D2", "Dgate") else None
        logj_null = [] if model.arm in ("T3", "T4") and not force else None
        for group in batches(ids, self.cfg.batch):
            pred, stats = self.forward(model, group, split, force=force, logj_null=logj_null,
                                       query_norms=query_norms)
            predictions.extend(pred.cpu().tolist())
            detail.extend(stats)
        labels = [self.data.labels[i] for i in ids]
        result = dict(
            rows=ids,
            groups=[self.data.groups[i] for i in ids],
            truth=labels,
            predictions=predictions,
            score=score(self.data.task, labels, predictions),
            routes=detail,
        )
        if query_norms is not None:
            if list(map(len, query_norms)) != list(map(len, detail)):
                raise ValueError("Expected one normalized input norm per query block")
            result["query_norms"] = query_norms
        if not math.isfinite(result["score"]):
            raise ValueError("Undefined score. Inspect constant predictions or labels.")
        if logj_null is not None:
            decisions = torch.cat(logj_null)
            if decisions.numel() != sum(map(len, detail)):
                raise ValueError("Expected one log(J) decision per evaluated anchor block")
            result["logj_null_count"] = int(decisions.sum().item())
        if model.arm in ("T2", "T3", "T4", "T5"):
            base = torch.stack([self.anchor_cache[i] for i in ids])
            diff = torch.tensor(predictions) - base
            result["sum_norm_ratio"] = float(
                diff.norm(dim=-1).sum() / base.norm(dim=-1).sum().clamp_min(1e-12)
            )
            result["correction_ratio"] = float(
                diff.norm() / base.norm().clamp_min(1e-12)
            )
        return result

    def positive_weight(self):
        """Project choice for RPI2241: weight positives using training labels only."""
        labels = np.array(self.data.labels)[self.data.indices["train"]]
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError("Expected both classes in training")
        return torch.tensor(float((labels == 0).sum() / (labels == 1).sum()), device=self.device)

    def fit(self, model, checkpoint=None, signature=None, resume=False):
        cfg = self.cfg
        binding = self.data.task == "binding"
        optimizer = (torch.optim.AdamW if binding else torch.optim.Adam)(
            model.parameters(), lr=cfg.lr, weight_decay=1e-5
        )
        if model.arm == "T3":
            intended = {p for layer in (model.project, model.query, model.key, model.null, model.attn)
                        for p in layer.parameters() if p.requires_grad}
            if {p for group in optimizer.param_groups for p in group["params"]} != intended:
                raise RuntimeError("T3 must optimize exactly the router and correctors")
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", patience=5
        )
        if binding:
            pos_weight = self.positive_weight()
        best = -math.inf
        history = []
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        if checkpoint and checkpoint.exists():
            if not resume:
                raise FileExistsError(
                    "Interrupted epoch record found. Specify --resume to continue."
                )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["signature"] != signature or state["device"] != self.device.type:
                raise ValueError("Checkpoint source, inputs, arm or device differ")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state(state["cuda"], self.device)
            for m, values in state["solver"].items():
                solver = model.filters[m]
                if cfg.mina_regbn:
                    solver.penalties = values
                    if len(values) != solver.updates.item():
                        raise ValueError("RegBN penalty history differs from the update count")
                    continue
                solver.m, solver.v, solver.lambda_set, solver.fallbacks = values
                for name in ("m", "v"):
                    if torch.is_tensor(getattr(solver, name)):
                        setattr(solver, name, getattr(solver, name).to(self.device))
            history, selected, best_rates = (
                state["history"],
                state["selected"],
                state["rates"],
            )
            best, weights = history[selected]["validation"], state["best"]
            del state
        steps = math.ceil(len(self.data.indices["train"]) / cfg.batch)
        if self.checked_regbn:
            for i, row in enumerate(history):
                verify_epoch(model.arm, i, row, steps, cfg.anchor)
        for epoch in range(len(history), cfg.epochs):
            if history and epoch - 1 - selected >= cfg.patience:
                break
            start = time.perf_counter()
            model.train()
            if cfg.mina_regbn:
                for solver in getattr(model, "filters", {}).values():
                    solver.penalty_checks = []
            counts = defaultdict(Counter)
            losses = []
            budget = 0
            for step, ids in enumerate(
                batches(self.data.indices["train"], cfg.batch, cfg.seed + epoch,
                        redistribute_tail=cfg.redistribute_tail and model.arm in ("R0", "R1", "R2", "R3"))
            ):
                optimizer.zero_grad(set_to_none=True)
                # RegBN estimates depend on the full batch. Slice only independent examples.
                micro = (
                    1 if binding and model.arm in ROUTED else 8 if binding else len(ids)
                )
                if self.data.regions is not None:
                    micro = 1
                if model.arm.startswith("R"):
                    micro = len(ids)
                total_loss = 0.0
                for group in batches(ids, micro):
                    p, stats = self.forward(model, group, "train", epoch, step,
                                            lr=optimizer.param_groups[0]["lr"])
                    # Reject an invalid projection before backpropagation or checkpointing.
                    if self.checked_regbn and model.arm in ("R2", "R3"):
                        context = f"{model.arm} epoch {epoch + 1} batch {step + 1} size {len(ids)}"
                        if set(model.filters) != set("DRP") - {cfg.anchor}:
                            raise ValueError(f"{context}: unexpected projection streams")
                        for stream, solver in model.filters.items():
                            if len(solver.penalty_checks) != step + 1:
                                raise ValueError(f"{context} {stream}: missing or duplicate update")
                            verify_projection(solver.penalty_checks[-1], f"{context} {stream}")
                    y = torch.tensor(
                        [self.data.labels[i] for i in group], device=self.device
                    )
                    if self.data.task == "classification":
                        loss = F.cross_entropy(p, y.long())
                    elif self.data.task == "expression":
                        loss = F.mse_loss(p, y.float())
                    elif binding:
                        loss = F.binary_cross_entropy_with_logits(
                            p.flatten(), y.float(), pos_weight=pos_weight
                        )
                    else:
                        loss = F.mse_loss(p.flatten(), y.float())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite training loss")
                    scaled = loss * (len(group) / len(ids))
                    scaled.backward()
                    total_loss += float(scaled.detach())
                    for m, values in count_routes(stats).items():
                        counts[m].update(values)
                    budget += sum(r[-1] for row in stats for r in row)
                optimizer.step()
                losses.append(total_loss)
            seconds = time.perf_counter() - start
            rates = {m: dict(d) for m, d in counts.items()}
            rate = sum(d["NULL"] for d in counts.values()) / max(
                1, sum(sum(d.values()) for d in counts.values())
            )
            # Calibrate these weights before scoring them. The sampled
            # training frequency above is a diagnostic, not the target.
            captured = [] if model.arm in ("T3", "T4", "D") else None
            probabilities = [] if captured is not None else None
            target_rate = (
                self.calibrate(model, capture=captured, capture_probabilities=probabilities)
                if model.arm in ROUTED else None
            )
            start = time.perf_counter()
            result = self.evaluate(model, "val")
            score_val = result["score"]
            if not binding:
                scheduler.step(score_val)
            history.append(
                dict(
                    epoch=epoch,
                    loss=float(np.mean(losses)),
                    validation=score_val,
                    training_seconds=seconds,
                    validation_seconds=time.perf_counter() - start,
                    candidate_token_pairs=budget,
                    training_counts=rates,
                    sampled_training_null=rate if model.arm in ROUTED else None,
                    expected_validation_null=target_rate,
                    regbn_fallbacks={
                        m: getattr(module, "fallbacks", 0)
                        for m, module in getattr(model, "filters", {}).items()
                    },
                    **({"regbn_penalty_checks": {
                        m: solver.penalty_checks for m, solver in model.filters.items()
                    }} if cfg.mina_regbn and getattr(model, "filters", None) else {}),
                    validation_counts=count_routes(result["routes"]),
                    peak_allocated=torch.cuda.max_memory_allocated(self.device)
                    if self.device.type == "cuda"
                    else None,
                )
            )
            if self.checked_regbn:
                verify_epoch(model.arm, epoch, history[-1], steps, cfg.anchor)
            if score_val > best:
                if captured is not None:
                    # History already travels with the best weights through resume.
                    # Keep the first winning epoch on ties, as for the weights.
                    if best > -math.inf:
                        history[selected].pop("validation_margins", None)
                        history[selected].pop("validation_null_probabilities", None)
                    history[epoch]["validation_margins"] = torch.cat(captured).float().tolist()
                    history[epoch]["validation_null_probabilities"] = probabilities
                best, selected, best_rates = score_val, epoch, rates
                if cfg.mina_regbn:
                    # Keep the best coefficients off GPU while fitting the next epoch.
                    weights = {k: v.to("cpu", copy=True) for k, v in model.state_dict().items()}
                else:
                    weights = copy.deepcopy(model.state_dict())
            del captured, probabilities
            if checkpoint:
                current = dict(
                    signature=signature,
                    device=self.device.type,
                    model=model.state_dict(),
                    optimizer=optimizer.state_dict(),
                    scheduler=scheduler.state_dict(),
                    rng=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state(self.device)
                    if self.device.type == "cuda"
                    else None,
                    solver={
                        m: f.penalties if cfg.mina_regbn else (f.m, f.v, f.lambda_set, getattr(f, "fallbacks", 0))
                        for m, f in getattr(model, "filters", {}).items()
                    },
                    selected=selected,
                    best=weights,
                    rates=best_rates,
                    history=history,
                )
                with tempfile.NamedTemporaryFile(
                    dir=checkpoint.parent, delete=False
                ) as handle:
                    torch.save(current, handle)
                os.replace(handle.name, checkpoint)
                del current
                print(
                    f"{model.arm} epoch {epoch + 1} validation {score_val:.5f}",
                    flush=True,
                )
            if epoch - selected >= cfg.patience:
                break
        model.load_state_dict(weights)
        model.eval()
        return dict(
            history=history,
            **({"optimizer_verified": True} if model.arm == "T3" else {}),
            best_epoch=selected,
            training_counts=best_rates,
            parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            offset=float(model.offset) if model.arm in ROUTED else None,
        )
