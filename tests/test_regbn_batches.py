"""Small CPU checks for the grouped stability final batch replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from execution.arcc.selective_correction import regbn_batches as batch


def test_common_draws_and_replacements():
    train = list(range(900))
    tails = [train[:12], train[12:24]]
    left, right = [list(batch.variants(train, tails, x)) for x in tails]
    assert left[12:] == right[12:]
    for i, (_, ids) in enumerate(left[:12]):
        assert [j for j in range(12) if ids[j] != train[j]] == [i]
    used = set()
    for (_, small), (_, large) in zip(left[12::2], left[13::2]):
        assert small == large[:12] and not used.intersection(large)
        used.update(large)
    assert len(used) == 768 and not used.intersection(train[:24])


@pytest.mark.parametrize("rule", ["mina", "github"])
def test_preserves_history(rule):
    torch.manual_seed(1234)
    cfg = batch.run.settings_for("stability", 0, grid=dict(D=8, P=8, R=8),
                                 mina_regbn=True, regbn_update=rule)
    fit = dict(best_epoch=1, identity=dict(settings=vars(cfg)), history=[dict(validation=.35)])
    state = {}
    for s in ("D", "P"):
        state[f"filters.{s}.updates"] = torch.tensor(6)
        state[f"filters.{s}.moments"] = torch.tensor([.07, .05], dtype=torch.float64)
    w = batch.current_weights(fit, state, 3)
    expected = (1 - cfg.lr*(.07/(1-.9**6))/(.05/(1-.99**6)+1e-8)**.5 if rule == "mina"
                else .02*(.07/(1-.9**2))/((.05/(1-.99**2))**.5+1e-8))
    assert w["D"] == pytest.approx(expected, abs=1e-12)
    raw = torch.randn(5, 10)
    old, new = [(torch.randn(n, 10), {s: torch.randn(n, 6) for s in w}) for n in (12, 32)]
    history = torch.randn(10, 6)
    saved = {s: raw @ ((1-w[s])*history + w[s]*(old[0].T @ old[1][s])) for s in w}
    actual = batch.perturb(saved, raw, old, new, w)
    for s in w:
        explicit = (1-w[s])*history + w[s]*(new[0].T @ new[1][s])
        torch.testing.assert_close(actual[s], raw @ explicit, atol=2e-5, rtol=2e-5)
    with pytest.raises(ValueError, match="count"):
        batch.current_weights(fit, state, 4)


def test_streamed_history_and_replay(monkeypatch):
    torch.manual_seed(42)
    widths = dict(D=5, R=6, P=4)
    cfg = batch.run.settings_for("stability", 0, grid=dict(D=8, P=8, R=8),
                                 mina_regbn=True, regbn_update="github")
    rows = [{s: torch.randn(7+i%2, w) for s, w in widths.items()} for i in range(18)]
    data = SimpleNamespace(indices={"train": list(range(12)), "val": list(range(12, 18))},
                           row=rows.__getitem__, outputs=1, task="regression")
    net = batch.redundancy.Redundancy(widths, 1, "R2", "R", lengths=cfg.grid, cohort=data,
                                      regbn_update="github")
    ids = batch.final_ids(dict(best_epoch=0), data.indices["train"])
    with torch.no_grad():
        net([rows[i] for i in ids], ids=ids, lr=cfg.lr)
        net.eval()
        pred = net(rows[12:])[0].flatten().tolist()
    row = dict(regbn_penalty_checks={s: solver.penalty_checks for s, solver in net.filters.items()},
               regbn_fallbacks=dict(D=0, P=0))
    fit = dict(identity=dict(settings=vars(cfg), widths=widths), history=[row], best_epoch=0,
               result=dict(rows=data.indices["val"], predictions=pred, truth=pred, score=1.))
    monkeypatch.setattr(batch, "variants", lambda *args: [("sample12", ids)])
    _, score, records = batch.replay(data, fit, net.state_dict(), cfg, [ids], "cpu")
    assert score == pytest.approx(1.)
    assert np.isclose(records[0]["change"], 0)
    fit["result"]["predictions"] = [0.]*6
    with pytest.raises(ValueError, match="reproduce"):
        batch.replay(data, fit, net.state_dict(), cfg, [ids], "cpu")
