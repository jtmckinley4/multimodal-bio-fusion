"""Fusion gain by prediction head: the plan's Delta(H) and I(H), with grouped intervals.

Mina's prediction-head plan (``docs/planning/Prediction_Head_Research_Plan (v4).docx``, section 3)
asks a question the project's other reports do not answer. Every comparison so far asks whether
a fused model beats a single encoder. This one asks whether *replacing the prediction head*
changes how much fusion is worth, which is a difference of differences:

    Delta(H) = S(fused, H) - S(single, H)
    I(H)     = Delta(H) - Delta(H0)

``S`` is the held-out score, ``H0`` is the TextCNN the project has fitted all along, and a
positive ``I(H)`` says the new head extracts more from the same fusion than the TextCNN did.
Reporting ``Delta`` alone cannot separate that from a head that simply predicts better
everywhere: a head that lifts the fused model and its single by the same amount has a higher
``S`` and an unchanged ``I``, which the plan calls a generic predictor benefit.

**The single is chosen on validation and then held fixed.** The plan writes ``Delta`` with a
maximum over the RNA and the protein single, and its own code carries the warning this module
implements: taking that maximum inside the bootstrap re-selects the winner in every draw and
biases ``Delta`` upward, because the draw that favors one single is the draw that reports it.
So the reference arm is chosen once, from seed-zero validation scores, with the declared
candidate order breaking ties, which is the rule
[`study_selection.select_anchor`](study_selection.py) applies in the gate and anchor studies.
Which arm was chosen is recorded beside every number that depends on it.

**DNA is reported, and it is outside the plan's Delta.** The plan's maximum runs over RNA and
protein, and the project fits a DNA single too. Both are kept: the primary ``Delta`` uses the
plan's two candidates, and a second one over all three singles is recorded beside it as
exploratory. Neither is allowed to stand in for the other, because a fusion gain measured
against a weaker reference is a larger number about a weaker claim.

**The interval is on I(H), resampled over groups, with seeds averaged inside each draw.** That
is the rule [`train.seed_averaged_bootstrap`](train.py) uses for every other paired comparison
here, and the reason is the same: a draw scores every arm of every head on one resample, so the
contrast stays paired, and whole groups move together so repeated measurements of one sequence
are not counted as independent evidence. ``I(H0)`` is zero by construction and its interval is
degenerate; it is reported anyway, because a reader should see that rather than infer it.

**Nothing partial is averaged.** Every head needs every arm at every declared seed, or the
report refuses and names what is missing. A head whose gain was selected at one seed can
average to a tie, which is why the plan asks for three seeds on every arm rather than on
finalists.

This module computes; it does not fit, and it does not decide. Which comparison is primary and
which are exploratory is declared by the caller and recorded, since the intervals are not
adjusted for multiple comparisons.
"""

from __future__ import annotations

import numpy as np

from .train import score_rows

SCHEMA = "prediction-heads.fusion-gain.v1"
# The head the project has fitted all along, and the reference I(H) is measured against.
BASELINE = "textcnn"
# The singles the plan's Delta maximizes over. DNA is reported beside them, not inside them.
PLAN_SINGLES = ("unimodal:rna", "unimodal:prot")


def _members(groups, rows):
    """The resampling units: whole groups of rows, in the order ``train`` builds them."""
    if groups is None:
        return [rows[index:index + 1] for index in range(len(rows))]
    _, inverse = np.unique(np.asarray(groups)[rows], return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    return np.split(rows[order], np.cumsum(np.bincount(inverse))[:-1])


def check_coverage(predictions, *, heads, arms, seeds):
    """Refuse a report whose panel is incomplete, naming every missing piece."""
    missing = []
    for head in heads:
        for arm in arms:
            runs = predictions.get(head, {}).get(arm)
            if runs is None:
                missing.append(f"{head}/{arm}")
                continue
            absent = [seed for seed in seeds if seed not in runs]
            if absent:
                missing.append(f"{head}/{arm} seeds {absent}")
    if missing:
        raise ValueError("The fusion-gain report needs every arm at every seed; missing "
                         + ", ".join(sorted(missing)))


def select_reference(validation, *, head, candidates, selection_seed=0):
    """The single-input arm this head's Delta is measured against, chosen once.

    Seed-zero validation scores decide it and the candidate order breaks ties, so the choice
    does not move with the test rows and cannot move inside a resample.
    """
    available = [arm for arm in candidates if arm in validation.get(head, {})]
    if not available:
        raise ValueError(f"{head}: no validation score for any of {list(candidates)}")
    scored = []
    for arm in available:
        score = validation[head][arm].get(selection_seed)
        if score is None or not np.isfinite(score):
            raise ValueError(f"{head}/{arm}: no finite seed-{selection_seed} validation score")
        scored.append((arm, float(score)))
    best = max(score for _, score in scored)
    return next(arm for arm, score in scored if score == best)


def fusion_gain(predictions, truth, *, task, fused_arm, heads, seeds, validation,
                groups=None, rows=None, singles=PLAN_SINGLES, exploratory_singles=(),
                baseline=BASELINE, draws=2000, seed=0, selection_seed=0):
    """Delta(H) and I(H) for every head, with a grouped paired interval on I(H).

    ``predictions[head][arm][seed]`` is that fit's per-row test prediction, every one scored on
    the rows of ``truth`` in the same order. ``validation[head][arm][seed]`` is its saved
    validation score, read rather than recomputed, and used only to choose the reference arm.
    """
    if baseline not in heads:
        raise ValueError(f"the baseline head {baseline!r} must be one of the reported heads")
    truth = np.asarray(truth)
    rows = np.arange(len(truth)) if rows is None else np.asarray(rows)
    candidates = tuple(singles)
    wider = tuple(dict.fromkeys(candidates + tuple(exploratory_singles)))
    arms = tuple(dict.fromkeys((fused_arm, *wider)))
    check_coverage(predictions, heads=heads, arms=arms, seeds=seeds)
    for head in heads:
        for arm in arms:
            for value in predictions[head][arm].values():
                if len(np.asarray(value)) != len(truth):
                    raise ValueError(f"{head}/{arm}: predictions do not match the test rows")

    references = {head: select_reference(validation, head=head, candidates=candidates,
                                         selection_seed=selection_seed) for head in heads}
    wider_references = ({head: select_reference(validation, head=head, candidates=wider,
                                                selection_seed=selection_seed) for head in heads}
                        if wider != candidates else dict(references))

    def averaged(head, arm, pick):
        """One arm's score on these rows, averaged over its seeds inside the draw."""
        runs = predictions[head][arm]
        return float(np.mean([score_rows(task, truth[pick], np.asarray(runs[s])[pick])
                              for s in seeds]))

    def delta(head, pick, reference):
        return averaged(head, fused_arm, pick) - averaged(head, reference[head], pick)

    observed = {head: {arm: averaged(head, arm, rows) for arm in arms} for head in heads}
    point = {head: delta(head, rows, references) for head in heads}
    wider_point = {head: delta(head, rows, wider_references) for head in heads}

    members = _members(groups, rows)
    rng = np.random.default_rng(seed)
    drawn = {head: np.empty(draws) for head in heads}
    for index in range(draws):
        pick = np.concatenate([members[g] for g in
                               rng.integers(0, len(members), len(members))])
        base = delta(baseline, pick, references)
        for head in heads:
            drawn[head][index] = delta(head, pick, references) - base
    report = {}
    for head in heads:
        low, high = np.percentile(drawn[head], [2.5, 97.5])
        report[head] = {
            "scores": observed[head],
            "reference": references[head],
            "delta": point[head],
            "I": point[head] - point[baseline],
            "ci_low": float(low), "ci_high": float(high),
            "above_zero": float((drawn[head] > 0).mean()),
            "exploratory_reference": wider_references[head],
            "exploratory_delta": wider_point[head],
            "exploratory_I": wider_point[head] - wider_point[baseline],
        }
    return {
        "schema": SCHEMA, "task": task, "fused_arm": fused_arm, "baseline": baseline,
        "heads": list(heads), "seeds": list(seeds),
        "delta_singles": list(candidates), "exploratory_singles": list(wider),
        "selection": {"rule": "highest saved validation score at the selection seed, "
                              "candidate order breaking ties, held fixed across the draws",
                      "selection_seed": selection_seed},
        "interval": {"statistic": "I(H) = Delta(H) - Delta(baseline)", "draws": draws,
                     "seed": seed, "rows": int(len(rows)), "groups": len(members),
                     "resampled": "groups" if groups is not None else "rows",
                     "seeds": "averaged inside each draw"},
        "heads_report": report,
    }


def gain_rows(report):
    """One flat row per head, for a table that can be read next to the plan's wording."""
    rows = []
    for head, entry in report["heads_report"].items():
        rows.append({
            "head": head, "fused": entry["scores"][report["fused_arm"]],
            "reference arm": entry["reference"],
            "reference": entry["scores"][entry["reference"]],
            "Delta(H)": entry["delta"], "I(H)": entry["I"],
            "I 95% low": entry["ci_low"], "I 95% high": entry["ci_high"],
            "resolves": ("above zero" if entry["ci_low"] > 0 else
                         "below zero" if entry["ci_high"] < 0 else "includes zero"),
        })
    return rows
