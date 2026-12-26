"""Read-only recovery against the full inference path on synthetic inputs."""

from dataclasses import asdict, replace
import json

import numpy as np
import pytest
import torch

from execution.arcc.selective_correction import regbn_diagnostics as diag
from test_selective_correction import fixture


@pytest.mark.parametrize("arm", ["R2", "R3"])
@pytest.mark.parametrize("pair", [False, True])
def test_recover(tmp_path, arm, pair):
    data = fixture(pair)
    data.indices["train"] = [2, 0, 3, 1]
    case = "rpi-rna" if pair else "ecoli-rna"
    cfg = diag.run.settings_for(case, 0, grid={m: 12 for m in data.row(0)}, mina_regbn=True)
    trial = diag.training.Trial(data, cfg, "cpu")
    net = trial.build(arm).eval()
    for j, solver in enumerate(net.filters.values()):
        solver.coeff[j::2].normal_(std=.05)
        solver.updates.fill_(2)
        # Two equal batch-to-previous-map distances of 0.2.
        solver.moments.copy_(torch.tensor([.2*(1-.9**2), .04*(1-.99**2)], dtype=torch.float64))
    ids = data.indices["val"]
    original = [data.row(i) for i in ids]
    folder = tmp_path / "seed0"
    folder.mkdir()
    weights = folder / (arm + ".pt")
    torch.save(net.state_dict(), weights)
    net.predict = torch.nn.Identity()
    expected, _ = net(original)
    identity = dict(case=case, settings=asdict(cfg), inputs=data.evidence, widths=trial.widths,
                    cohort=diag.run.fingerprint([data.indices, data.groups, data.labels]),
                    task=data.task, outputs=data.outputs)
    result = dict(rows=ids, truth=[data.labels[i] for i in ids], groups=[data.groups[i] for i in ids])
    record = dict(identity=identity, result=result, weights_sha256=diag.inputs.digest(weights),
                  arm=arm, split="val", best_epoch=1)
    (folder / (arm + ".json")).write_text(json.dumps(record))
    fit, saved = diag.read_weights(tmp_path, case, cfg, arm, 0)
    actual, _ = diag.validation_model(fit, saved, data)(original)
    torch.testing.assert_close(actual, expected)
    for row in diag.projection_change(fit, saved):
        assert row["Recent mean change"] == pytest.approx(.2)
        assert row["Recent RMS change"] == pytest.approx(.2)
    probe = None if pair else {}
    for row in diag.feature_summary(fit, saved, data, probe=probe):
        m = row["Stream"]
        if probe is not None:
            torch.testing.assert_close(torch.from_numpy(probe[m][arm, 0]),
                                       torch.stack([v[m].mean(0) for v in expected]).double())
            assert probe["groups"].tolist() == result["groups"]
        ratios = [float((x[m]-y[m]).norm()/x[m].norm()) for x,y in zip(original, expected)]
        assert row["Median relative change"] == pytest.approx(np.median(ratios), rel=1e-5)
        assert 0 <= row["CKA before"] <= 1.000001
        assert row["CKA change"] == pytest.approx(row["CKA after"] - row["CKA before"])
    with pytest.raises(MemoryError):
        diag.validation_model(fit, saved, data, max_factor_bytes=1)
    with pytest.raises(ValueError, match="Cohort"):
        diag.validation_model(fit, saved, replace(data, evidence={"wrong": True}))
    with pytest.raises(ValueError, match="configuration"):
        diag.read_weights(tmp_path, case, replace(cfg, batch=16), arm, 0)
    record["weights_sha256"] = "wrong"
    (folder / (arm + ".json")).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="checksum"):
        diag.read_weights(tmp_path, case, cfg, arm, 0)


def test_constant_features():
    assert diag.similarity(np.ones((5, 3)), np.eye(5)) is None


def test_nested_probe_matches_independent_grouped_ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(32)
    groups = np.repeat(np.arange(75), 2)
    x = rng.normal(size=(len(groups), 6))
    y = x[:, :3] + rng.normal(size=(len(groups), 3))
    alphas = (.1, 1., 100.)
    errors, chosen = diag.ridge_errors(x, {"before": y}, groups, alphas, 42)
    seen = np.zeros(len(groups))
    for i, (train, held) in enumerate(diag.grouped_folds(groups)):
        assert set(groups[held]).isdisjoint(groups[train])
        seen[held] += 1

        def loss(fit, val, alpha):
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            return np.square(y[val] - model.fit(x[fit], y[fit]).predict(x[val])).sum(axis=1)

        inner = diag.grouped_folds(groups[train], n_splits=3, seed=43+i)
        best = min(alphas, key=lambda a: sum(loss(train[t], train[v], a).sum() for t, v in inner))
        assert best == chosen["before"][i]
        np.testing.assert_allclose(errors["before"][held], loss(train, held, best))
    assert np.all(seen == 1)


def test_paired_resampling_repeats_whole_groups_and_recenters():
    y = np.array([[2., 3.], [1., 5.], [2., 8.], [7., 2.]])
    err = np.array([1., 4., 3., 2.])
    index = np.array([0, 0, 1, 2])
    score, loss, var = diag.probe_scores(y, err, index, np.array([[2., 0., 1.]]))
    rows = [0, 1, 0, 1, 3]
    total = np.square(y[rows] - y[rows].mean(0)).sum()
    assert score[0] == pytest.approx(1 - err[rows].sum() / total)
    assert loss[0] / var[0] == pytest.approx(1 - score[0])


def test_paired_probe_contrasts():
    rng = np.random.default_rng(44)
    x = rng.normal(size=(150, 5))
    targets = {"before": x[:, :2]}
    for s in range(3):
        targets["R2", s] = rng.normal(size=(150, 2))
        targets["R3", s] = targets["before"]
    probe = {"RNA": x, "groups": np.repeat(np.arange(75), 2), "D": targets, "P": targets}
    detail, summary = diag.paired_probes(probe, [.1, 1.], draws=50)
    assert len(detail) == 12 and len(summary) == 6
    assert summary[0]["Mean ΔR²"] < 0
    assert summary[1]["Paired 95% interval"] == [0., 0.]
    assert summary[0]["Paired 95% interval"] == summary[2]["Paired 95% interval"]
    assert summary == diag.paired_probes(probe, [.1, 1.], draws=50)[1]
