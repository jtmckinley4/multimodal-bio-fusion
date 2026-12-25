"""Release the two mRNA-FM cases only after the E. coli positive control passes."""

import json
import os
from pathlib import Path

import torch

from shared_code.fusion.selective import inputs, report


def evaluate(folder, source, device):
    """Check the saved validation panel only. Missing or inconsistent evidence raises."""
    panel = report.read_panel(folder, [f"T{i}" for i in range(6)], split="val")
    identity = panel["T0"][0]["identity"]
    settings = identity["settings"]
    expected = dict(anchor="P", policy="P1", target=32, shuffle="positions", randomized=False)
    if (identity["case"] != "ecoli-protein" or identity["task"] != "classification"
            or identity["source"] != source or identity["inputs"]["encoders"] !=
            {"dna": "ntv2_100m", "rna": "rnafm", "prot": "esm2_8m"}
            or any(settings[k] != v for k, v in expected.items())):
        raise ValueError("Unexpected Stage 0 protein configuration or source")

    checks = ("T0 frozen without gradients", "T0 state unchanged", "Separate parameters")
    totals = []
    for seed, anchor in enumerate(panel["T0"]):
        t3 = panel["T3"][seed]
        if not all(t3["anchor_checks"][key] is True for key in checks):
            raise ValueError(f"Seed {seed}: frozen T0 verification failed")
        result = anchor["result"]
        labels = torch.tensor(result["truth"], device=device)
        n = labels.numel()
        if (labels.shape != (n,) or not n or len(set(result["rows"])) != n
                or len(result["rows"]) != n or len(result["groups"]) != n
                or not ((labels >= 0) & (labels < 3) & (labels == labels.long())).all()):
            raise ValueError(f"Seed {seed}: invalid validation rows")
        if t3["result"]["forced_null"] != result["predictions"]:
            raise ValueError(f"Seed {seed}: forced NULL changed T0 logits")
        correct = {}
        for arm, fits in panel.items():
            fit = fits[seed]
            path = folder / f"seed{seed}" / f"{arm}.pt"
            if inputs.digest(path) != fit["weights_sha256"]:
                raise ValueError(f"Changed weights: {path}")
            if arm in ("T2", "T3", "T4", "T5") and fit["dependencies"]["T0"] != anchor["weights_sha256"]:
                raise ValueError(f"Seed {seed}: {arm} used different anchor weights")
            scores = torch.tensor(fit["result"]["predictions"], dtype=torch.float64, device=device)
            if scores.shape != (n, 3) or not torch.isfinite(scores).all():
                raise ValueError(f"Seed {seed}: invalid {arm} predictions")
            correct[arm] = int((scores.argmax(1) == labels).sum())
        totals.append(correct)

    # All three seeds share validation rows. Integer counts keep the inclusive
    # 2.5 percentage point boundary exact even when floating point scores round.
    gains = {ref: sum(c["T3"] - c[ref] for c in totals) for ref in ("T0", "T4")}
    comparisons = report.compare(
        {arm: panel[arm] for arm in ("T0", "T3", "T4")},
        [("T3", "T0"), ("T3", "T4")], draws=2000, seed=42, minimum=0.025
    )
    return dict(passed=40 * gains["T0"] >= 3 * n and gains["T4"] > 0,
                rows_per_seed=n, correct_by_seed=totals, comparisons=comparisons,
                source=source, cohort=identity["cohort"], split="val")


if __name__ == "__main__":
    import run  # Newton's verified pilot runner, on PYTHONPATH

    root = Path(os.environ["ARCC_RESULTS_ROOT"]) / "stage0"
    decision = evaluate(root / "ecoli-protein/P1", run.source(), "cuda")
    output = root / f"positive-control-{os.environ['SLURM_JOB_ID']}.json"
    text = json.dumps(decision, allow_nan=False, indent=2)
    print(text, flush=True)
    with output.open("x") as stream:
        stream.write(text)
    if not decision["passed"]:
        raise SystemExit("Positive control missed the validation criteria. Stop for review.")
