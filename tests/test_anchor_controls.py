"""Small synthetic cohorts only. No benchmark data, notebooks or cluster access."""

import json
from dataclasses import asdict

import numpy as np
import pytest
import torch

from execution.arcc.selective_correction import anchor_controls as ac
from execution.arcc.selective_correction import validation_replay as vr


def test_replay_counts_declined_rna_and_ties():
    scores = np.array([[1, 2, 2], [2, 2, 1], [1, 3, 2]])
    item = dict(seed=1, epoch_index=0, replay=dict(margins=vr.summarize(scores), max_logit_error=0))
    routes = [[["P", 0, 32, choice] for choice in ([], [["D", 0]], [["R", 0]])]]
    counts = vr.route_counts(item, routes)
    assert counts["declined_rna"] == counts["null_wins"] == 1
    assert counts["rna_difference"] == counts["dna_difference"] == 0
    with pytest.raises(ValueError, match="routes"):
        vr.route_counts(item, [])


def test_replay_pairs_before_resampling():
    intact = np.array([[1, 0], [0, 1]], dtype=float)
    correct = dict(replay=intact, positions=1 - intact, matched=intact / 2, donor=np.ones_like(intact))
    intervals = dict(vr.paired_drops(correct, 100, 42))
    for key, expected in (("positions", 0), ("matched", .25), ("donor", -.5)):
        np.testing.assert_allclose(intervals[key], [expected, expected])


def cohort():
    rng = torch.Generator().manual_seed(7)
    rows = [{m: torch.randn(8, d, generator=rng) for m, d in zip("DRP", (5, 6, 4))}
            for _ in range(24)]

    def row(i):
        assert i < 24, "Test features must never be read"
        return rows[i]

    return ac.inputs.Cohort("classification", 3,
                            dict(train=list(range(20)), val=list(range(20, 24)), test=[24]),
                            [str(i // 2) for i in range(25)], [i % 3 for i in range(25)], row, {})


def test_groups_and_constant():
    data = cohort()
    plan = list(ac.folds(data, 1))
    assert len(plan) == 5 and plan == list(ac.folds(data, 1))
    assert sorted(i for part in plan for i in part["held"]) == data.indices["train"]
    for part in plan:
        assert sorted(sum(part.values(), [])) == data.indices["train"]
        assert sum(len({data.groups[i] for i in ids}) for ids in part.values()) == 10
    model = ac.Constant()
    base = torch.randn(8, 3)
    torch.testing.assert_close(model(base), base)
    assert sum(p.numel() for p in model.parameters()) == 3
    model(base).sum().backward()
    torch.testing.assert_close(model.bias.grad, torch.full((3,), 8.0))


def test_validation_comparison(tmp_path, monkeypatch):
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        check_comparison(tmp_path, monkeypatch)
    finally:
        torch.set_num_threads(before)


def check_comparison(root, monkeypatch):
    data = cohort()
    archive = []
    monkeypatch.setattr(ac, "ARCHIVE", archive)
    for seed in range(3):
        cfg = ac.training.Settings("P", seed, 1, 1, 0.001, batch=4, target=4, dr=4, da=8)
        trial = ac.training.Trial(data, cfg, "cpu")
        identity = dict(case=ac.CASE, task=data.task, outputs=3, inputs={}, source="historical",
                        widths=trial.widths, settings=asdict(cfg),
                        cohort=ac.run.fingerprint([data.indices, data.groups, data.labels]))
        original = root / f"seed{seed}"
        for arm in ("T0", *ac.REUSED):
            ac.run.run(trial, original, arm, identity, "fit")
        archive.append(ac.run.fingerprint({
            arm: json.loads((original / f"{arm}.json").read_text()) for arm in ("T0", *ac.REUSED)
        }))
        hashes = {p: ac.inputs.digest(p) for p in original.iterdir()}
        ac.compare_seed(data, cfg, "cpu", root)
        saved = root / "anchor-controls" / f"seed{seed}"
        assert len(list(saved.glob("*.json"))) == 12  # Frozen baseline plus 11 fits.
        assert not list(saved.glob("in-sample-T*"))
        assert hashes == {p: ac.inputs.digest(p) for p in original.iterdir()}
    panel = ac.read_controls(root)
    assert len(panel) == 11
    for arm in ac.REUSED:
        for seed, fit in enumerate(panel[f"in-sample-{arm}"]):
            assert fit == json.loads((root / f"seed{seed}/{arm}.json").read_text())
    assert len(ac.report.compare(panel, list(ac.pairs()), draws=5)) == 15
    for mode in ac.MODES:
        for seed, fit in enumerate(panel[f"{mode}-constant"]):
            logits = np.array(panel["T0"][seed]["result"]["predictions"])
            shift = np.array(fit["result"]["predictions"]) - logits
            assert fit["parameters"] == 3 and np.max(np.ptp(shift, axis=0)) < 1e-6
            np.testing.assert_allclose(panel[f"{mode}-T3"][seed]["result"]["forced_null"], logits)
    # The archived fits record T0's weight hash. Only the two new constants
    # both record the digest of their respective training logits.
    assert (panel["in-sample-constant"][0]["dependencies"]["logits"] !=
            panel["out-of-fold-constant"][0]["dependencies"]["logits"])
    monkeypatch.setattr(ac.training.Trial, "fit", lambda *a: pytest.fail("Refit during resume"))
    ac.compare_seed(data, cfg, "cpu", root, resume=True)
    archived = root / "seed2/T5.json"
    raw = archived.read_text()
    archived.write_text("{}")
    with pytest.raises(ValueError, match="Unverified"):
        ac.compare_seed(data, cfg, "cpu", root, resume=True)
    with pytest.raises(ValueError, match="Unverified"):
        ac.read_controls(root)
    archived.write_text(raw)
    path = root / "anchor-controls/seed0/out-of-fold-T2.json"
    record = json.loads(path.read_text())
    record["dependencies"]["T0"] = "wrong"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Mismatched"):
        ac.read_controls(root)
