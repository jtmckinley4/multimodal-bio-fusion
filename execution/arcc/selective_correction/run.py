"""Execute one explicitly selected experiment. Default action only checks inputs."""

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion.selective import flat_regbn, inputs, model, redundancy, training  # noqa: E402
from shared_code.fusion.selective import motifs, report, transcripts  # noqa: E402
from shared_code.fusion.selective.blocks import partition  # noqa: E402

# Primary settings are provisional until approved. Positive control then the two strong anchors.
CASES = {
    **{k: (k, "rnafm", "R", ("A1", "D", "D2")) for k in transcripts.TRANSCRIPTS},
    "ecoli-protein": ("ecoli_proteins", "rnafm", "P", model.STAGE0),
    "stability": (
        "mrna_stability",
        "mrnafm",
        "R",
        model.STAGE0 + ("R0", "R1", "R2", "R3"),
    ),
    "ecoli-rna": (
        "ecoli_proteins",
        "mrnafm",
        "R",
        model.STAGE0 + model.FEATURE + ("R0", "R1", "R2", "R3"),
    ),
    "rpi-rna": (
        "rpi2241",
        "left",
        "P",
        tuple(a for a in model.FEATURE if a != "C") + ("R0", "R1", "R2", "R3"),
    ),
    "rpi-protein": (
        "rpi2241",
        "right",
        "P",
        tuple(a for a in model.FEATURE if a != "C") + ("R0", "R1", "R2", "R3"),
    ),
}


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def source():
    # The upload manifest still checks every file. Only the display helper is
    # excluded from fit identity so a dropdown edit cannot invalidate weights.
    shared = ROOT / "Code/shared_code"
    files = [Path(__file__), *(p for p in shared.rglob("*.py") if p != shared / "notebook.py")]
    return fingerprint(
        {p.relative_to(ROOT).as_posix(): inputs.digest(p) for p in files}
    )


def save(path, record):
    raw = json.dumps(record, allow_nan=False)
    with path.open("x", encoding="utf8") as f:
        f.write(raw)


def load_fit(folder, arm, identity, trial):
    meta = json.loads((folder / f"{arm}.json").read_text())
    weights = folder / f"{arm}.pt"
    if (
        meta["identity"] != identity
        or meta["arm"] != arm
        or inputs.digest(weights) != meta["weights_sha256"]
    ):
        raise ValueError(f"Incompatible {arm} fit")
    net = trial.build(arm)
    net.load_state_dict(
        torch.load(weights, map_location=trial.device, weights_only=True)
    )
    net.random_rates = meta.get("random_rates", {})
    net.eval()
    return net, meta


def run(trial, folder, arm, identity, action, resume=False):
    folder.mkdir(exist_ok=True, parents=True)
    split = "val" if action == "fit" else "test"
    deps = {}
    if arm in ("T2", "T3", "T4", "T5"):
        anchor, ref = load_fit(folder, "T0", identity, trial)
        deps["T0"] = ref["weights_sha256"]
        anchor.requires_grad_(False)
        if action == "fit":
            trial.cache_anchor(anchor, "train")
        trial.cache_anchor(anchor, split)
    if arm == "E":
        _, ref = load_fit(folder, "D", identity, trial)
        deps["D"] = ref["weights_sha256"]
    if action == "fit":
        weights = folder / f"{arm}.pt"
        if weights.exists() or (folder / f"{arm}.json").exists():
            raise FileExistsError(
                "Preserve the existing fit. Use a separate output folder."
            )
        net = trial.build(arm)
        if arm == "E":
            net.random_rates = ref["training_counts"]
        signature = fingerprint([identity, arm, deps, getattr(net, "random_rates", {})])
        if arm == "T3":
            # T3 receives only detached logits. Check both ends of the fit,
            # independently of the forced-NULL comparison during evaluation.
            before = {k: v.detach().clone() for k, v in anchor.state_dict().items()}
            if any(x.requires_grad for x in trial.anchor_cache.values()):
                raise ValueError("T0 predictions must be detached")
        meta = trial.fit(net, folder / f"{arm}.checkpoint.pt", signature, resume)
        if arm == "T3":
            checks = {
                "T0 frozen without gradients": all(
                    not p.requires_grad and p.grad is None for p in anchor.parameters()
                ),
                "T0 state unchanged": all(
                    torch.equal(before[k], v) for k, v in anchor.state_dict().items()
                ),
                "Separate parameters": set(anchor.parameters()).isdisjoint(net.parameters()),
            }
            if not all(checks.values()):
                raise RuntimeError(f"Frozen T0 verification failed: {checks}")
            meta["anchor_checks"] = checks
        with weights.open("xb") as f:
            torch.save(net.state_dict(), f)
        meta.update(
            weights_sha256=inputs.digest(weights),
            random_rates=getattr(net, "random_rates", {}),
            dependencies=deps,
        )
    else:
        net, meta = load_fit(folder, arm, identity, trial)
        if meta["dependencies"] != deps:
            raise ValueError("Reference weights have changed")
    start = time.perf_counter()
    result = trial.evaluate(net, split, record_norms=True)
    seconds = time.perf_counter() - start
    if arm in model.ROUTED:
        disabled = trial.evaluate(net, split, force=True)
        result["forced_null"] = disabled["predictions"]
        result["forced_null_score"] = disabled["score"]
        result["all_null"] = all(not t[3] for row in result["routes"] for t in row)
    suffix = "" if action == "fit" else "-test"
    record = dict(meta, arm=arm, identity=identity, split=split,
                  evaluation_seconds=seconds, result=result)
    if arm == "D" and split == "val":
        check = report.verify_cutoff(record)
        if check["Status"] != "Verified":
            raise ValueError("Missing D calibration evidence")
        print("D validation cutoff", check, flush=True)
    save(folder / f"{arm}{suffix}.json", record)
    print(arm, split, result["score"], flush=True)


def output_root(args, arms):
    """Split Newton uploads by study. Leave the checkout and earlier packages unchanged."""
    results = Path("outputs")
    if "ARCC_LAYOUT_ROOT" in os.environ:
        results = Path(os.environ["ARCC_RESULTS_ROOT"])
        base = Path(os.environ["ARCC_LAYOUT_ROOT"])
        if (ROOT != base / "execution" / ROOT.name or results != base / "results" / ROOT.name
                or results.resolve() != results):
            raise ValueError("Central layout does not match this workspace")
        if args.out and not args.out.resolve().is_relative_to(results):
            raise ValueError("Keep outputs in this experiment's results directory")
    marker = ROOT / "workspace.txt"
    if not marker.exists():
        return args.out or results / "selective"
    workspace = marker.read_text().strip()
    if workspace == "regbn":
        if (args.case not in {"ecoli-rna", "stability", "rpi-rna", "rpi-protein"}
                or any(not arm.startswith("R") for arm in arms)
                or args.policy != "P1" or args.action in ("extract", "annotate")):
            raise ValueError("Use the selective-correction workspace for this comparison")
        study = "regbn"
    elif workspace == "selective-correction":
        if any(arm.startswith("R") for arm in arms):
            raise ValueError("Use the regbn workspace for R0 through R3")
        if any(arm in model.STAGE0 for arm in arms):
            if not set(arms) <= set(model.STAGE0):
                raise ValueError("Run Stage 0 separately from feature corrections")
            study = "stage0"
        elif args.policy != "P1" or args.case in transcripts.TRANSCRIPTS:
            study = "partitioning"
        else:
            study = "selective-attention"
    else:
        raise ValueError("Unknown Newton workspace")
    return args.out or results / study


def settings_for(case, seed, *, condition=None, **options):
    """Resolve the same training defaults for the command and notebook preview."""
    key, _, anchor, _ = CASES[case]
    pair = key == "rpi2241"
    settings = (training.EcoliRegBNSettings if case == "ecoli-rna" and options.get("mina_regbn")
                else training.Settings)
    return settings(
        condition or anchor, seed, 50 if pair else 500,
        5 if pair else 20, 1e-3 if pair else 3e-5,
        **options
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    parser.add_argument("--cache", type=Path, required="ARCC_LAYOUT_ROOT" not in os.environ)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--action",
        choices=("check", "extract", "annotate", "fit", "test"),
        default="check",
    )
    parser.add_argument("--arms", nargs="+")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checked-regbn", action="store_true",
                        help="Fit the coding RegBN panel with a per-case seed 0 prerequisite.")
    parser.add_argument("--seed", type=int, choices=range(3), default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--regbn", type=Path, default=ROOT / "third_party/regbn")
    parser.add_argument("--policy", choices=("P1", "P2", "P3", "P4"), default="P1")
    parser.add_argument("--data", type=Path, help="Transcript source directory")
    parser.add_argument(
        "--motif", action="append", help="Stream and MEME file, e.g. R=library.meme"
    )
    parser.add_argument("--provenance")
    parser.add_argument("--threshold", type=float, default=1e-4)
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--randomized", action="store_true")
    parser.add_argument("--target", type=int, default=32)
    parser.add_argument(
        "--shuffle", choices=["positions", "examples"], default="positions"
    )
    parser.add_argument(
        "--grid",
        type=json.loads,
        help="Fixed lengths as JSON. Defaults to case lengths with --mina-regbn, otherwise means.",
    )
    parser.add_argument("--mina-regbn", action="store_true",
                        help="Section 9 equations on a fixed grid. Map limit bounds each change tile.")
    parser.add_argument("--map-limit-mib", type=int, default=512)
    parser.add_argument("--regbn-update", choices=("mina", "github"), default="mina",
                        help="Optional pinned GitHub update for flattened R2/R3 only.")
    parser.add_argument("--condition", choices=["D", "R", "P"])
    args = parser.parse_args()
    key, setting, _, allowed = CASES[args.case]
    pair = key == "rpi2241"
    transcript = key in transcripts.TRANSCRIPTS
    if args.cache is None:
        key_name = "ARCC_PAIR_CACHE_ROOT" if pair else "ARCC_CACHE_ROOT"
        args.cache = Path(os.environ["ARCC_REGION_CACHE_ROOT" if transcript else key_name])
    if transcript and key != "gtex-pilot" and not args.data and "ARCC_LAYOUT_ROOT" in os.environ:
        args.data = Path(os.environ["ARCC_REGION_DATA_ROOT"])
    arms = args.arms or []
    if args.checked_regbn and (
        args.case not in ("ecoli-rna", "stability") or args.action != "fit"
        or arms != ["R0", "R1", "R2", "R3"] or not args.mina_regbn
        or args.condition or args.grid is not None or args.policy != "P1"
        or args.device != "cuda" or not args.resume
    ):
        parser.error("Use the checked RegBN launcher with its fixed panel and CUDA settings")
    if args.regbn_update == "github" and (not args.mina_regbn or not arms or set(arms) - {"R2", "R3"}):
        parser.error("Use --regbn-update github with --mina-regbn and only R2 and/or R3")
    args.out = output_root(args, arms)
    if args.action in ("extract", "annotate") and (
        arms or args.resume or args.randomized or args.policy != "P1"
    ):
        parser.error("Prepare inputs separately from the model and partition choice")
    if args.action == "extract" and (not transcript or args.annotations):
        parser.error("Only full transcript caches can be extracted here")
    if args.action == "annotate":
        if not (args.annotations and args.motif and args.provenance):
            parser.error("Supply --annotations output, --motif and --provenance")
    elif args.motif or args.provenance or args.threshold != 1e-4:
        parser.error("Scanner settings require --action annotate")
    if args.data and not transcript:
        parser.error("--data applies only to transcript cases")
    if (
        not set(arms) <= set(allowed)
        or (not arms and args.action in ("fit", "test"))
        or (args.condition and any(not a.startswith("R") for a in arms))
    ):
        parser.error("Choose applicable arms. --condition applies to RegBN only.")
    if args.policy == "P4" and not args.annotations:
        parser.error("Boundary comparisons need annotations and fixed architecture")
    if args.annotations and set(arms) - {"D", "A1", "D2"}:
        parser.error("Annotation comparisons require a fixed model")
    if args.randomized and args.policy == "P1":
        parser.error("Shuffle a biological partition")
    if args.policy == "P2":
        parser.error("P2 needs a separate nucleotide-level coding comparison")
    if args.policy == "P3" and (not transcript or args.annotations):
        parser.error("P3 uses transcript region coordinates only")
    if args.mina_regbn and args.grid is None:
        args.grid = flat_regbn.default_grid(args.case)
    if args.mina_regbn and (not args.grid or not arms or args.map_limit_mib < 1):
        parser.error("--mina-regbn needs R arms, --grid and a positive tile budget")
    if args.grid is not None and (
        not isinstance(args.grid, dict)
        or not args.grid
        or not arms
        or any(not arm.startswith("R") for arm in arms)
    ):
        parser.error("A fixed grid applies only to a RegBN panel")
    cfg = settings_for(
        args.case, args.seed, condition=args.condition,
        shuffle=args.shuffle,
        grid=args.grid, mina_regbn=args.mina_regbn, regbn_update=args.regbn_update,
        map_limit=args.map_limit_mib * 1024**2,
        target=args.target,
        policy=args.policy,
        randomized=args.randomized,
    )
    with ExitStack() as stack:
        data = (
            transcripts.transcripts(
                stack,
                args.cache,
                key,
                args.data
                or (
                    ROOT / "datasets"
                    if key == "gtex-pilot"
                    else ROOT / ".data-cache/mrnabench"
                ),
                args.device if args.action == "extract" else None,
            )
            if transcript
            else inputs.pairs(
                stack, args.cache, ROOT / "Code/stage4/data/pairs/rpi2241", setting
            )
            if pair
            else inputs.coding(stack, args.cache, key, setting)
        )
        if args.action == "extract":
            print("Verified full-transcript cache", key)
            return
        if args.action == "annotate":
            motifs.annotate(
                data, args.motif, args.threshold, args.annotations, args.provenance
            )
            print("Created", args.annotations)
            return
        annotations = {}
        if args.annotations:
            ann = json.loads(args.annotations.read_text())
            if (
                ann["source"] != data.evidence["source"]
                or not ann["provenance"]
                or ann["available_at_inference"] is not True
            ):
                raise ValueError(
                    "Verify annotation source, coordinates and availability"
                )
            if ann.get("scanner") == "FIMO" and ann.get(
                "sequences"
            ) != motifs.sequence_digest(data):
                raise ValueError("Scanner input order or sequence content changed")
            annotations = ann["rows"]
            if any(not annotations.get(str(i)) for i in range(len(data.labels))):
                raise ValueError(
                    "Use the same annotation-eligible cohort for all comparisons"
                )
        trial = training.Trial(data, cfg, args.device, annotations, args.regbn)
        if args.policy in ("P3", "P4"):
            changed = False
            randomized_changed = False
            if cfg.randomized:
                from dataclasses import replace

                control = training.Trial(
                    data, replace(cfg, randomized=False), "cpu", annotations, args.regbn
                )
            for split, ids in data.indices.items():
                for i in ids:
                    rows, spans = trial.load([i], split, "D")
                    if annotations and not set(annotations[str(i)]) <= set(rows[0]):
                        raise ValueError("Unknown annotated modality")
                    if split == "test":
                        continue
                    if cfg.randomized:
                        randomized_changed |= spans != control.load([i], split, "D")[1]
                    changed |= any(
                        parts != partition(len(rows[0][m]), cfg.target)
                        for m, parts in spans[0].items()
                    )
            if not changed:
                raise ValueError(
                    "Partition duplicates P1 on training and validation rows"
                )
            if cfg.randomized and not randomized_changed:
                raise ValueError("Shuffling retained all biological boundaries")
        if args.grid is not None:
            print(
                "Equivalent dense FP32 map bytes" if cfg.mina_regbn else "RegBN FP32 map bytes",
                redundancy.matrix_bytes(trial.widths, cfg.anchor, args.grid),
            )
            if cfg.mina_regbn:
                needed = flat_regbn.history_bytes(trial.widths, cfg.grid, len(data.indices["train"]))
                print("RegBN FP32 basis and coefficients (bytes)", needed, "tile limit", cfg.map_limit)
                if trial.device.type == "cuda" and needed + cfg.map_limit > torch.cuda.mem_get_info(trial.device)[0]:
                    raise MemoryError("Insufficient free memory for the RegBN history and tile")
            for i in range(len(data.labels)):
                if any(len(v) > args.grid[m] for m, v in data.row(i).items()):
                    raise ValueError("RegBN grid would truncate an input")
        if not args.mina_regbn and set(arms) & {"R2", "R3"}:
            redundancy.estimator(args.regbn)
        identity = dict(
            case=args.case,
            settings=asdict(cfg),
            task=data.task,
            outputs=data.outputs,
            widths=trial.widths,
            source=source(),
            inputs=data.evidence,
            cohort=fingerprint([data.indices, data.groups, data.labels]),
            annotations=inputs.digest(args.annotations) if args.annotations else None,
            numpy=np.__version__,
            torch=str(torch.__version__),
            regbn_revision="mina-v10-section9" if cfg.mina_regbn else redundancy.REVISION,
        )
        if cfg.regbn_update == "github":
            identity["update_revision"] = redundancy.REVISION
        folder = (
            args.out
            / args.case
            / cfg.result_folder
            / f"seed{args.seed}"
        )
        print(args.case, trial.widths, fingerprint(identity), folder)
        if args.checked_regbn:
            sys.path.insert(0, str(ROOT))
            from execution.arcc.selective_correction.regbn_checks import fit_panel
            fit_panel(trial, folder, identity, run)
            return
        if args.action == "check":
            for arm in arms:
                trial.build(arm)
            return
        for arm in arms:
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / f"{arm}.lock").open("a") as lock:
                if sys.platform == "linux":
                    import fcntl

                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(trial, folder, arm, identity, args.action, args.resume)


if __name__ == "__main__":
    if (ROOT / "newton_layout.py").is_file():
        sys.path.insert(0, str(ROOT))
        from newton_layout import activate
        activate(ROOT)
    main()
