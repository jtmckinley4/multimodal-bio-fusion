"""Checks on the prediction-head fusion-gain report: Delta(H), I(H) and their interval."""

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import prediction_head_report as report  # noqa: E402

SEEDS = (0, 1, 2)
FUSED = "concat"
RNA, PROT, DNA = "unimodal:rna", "unimodal:prot", "unimodal:dna"


def panel(truth, *, fused, rna, prot, dna=None, heads=("textcnn", "attention_pooling")):
    """Predictions for every head, arm and seed, built from per-arm noise levels.

    ``fused`` and the singles give each head's distance from the truth, so a head that is
    better at reading the fusion than at reading one stream shows up as a larger Delta.
    """
    rng = np.random.default_rng(0)
    predictions, validation = {}, {}
    for head in heads:
        predictions[head], validation[head] = {}, {}
        for arm, levels in (("concat", fused), (RNA, rna), (PROT, prot), (DNA, dna)):
            if levels is None:
                continue
            noise = levels[head]
            predictions[head][arm] = {
                seed: truth + rng.normal(0, noise, len(truth)) for seed in SEEDS}
            # A saved validation score, read rather than recomputed: lower noise scores higher.
            validation[head][arm] = {seed: 1.0 - noise for seed in SEEDS}
    return predictions, validation


class FusionGainTests(unittest.TestCase):
    def setUp(self):
        self.truth = np.linspace(0.0, 10.0, 120)
        self.groups = np.repeat(np.arange(40), 3)   # three rows per sequence

    def run_report(self, predictions, validation, **kwargs):
        return report.fusion_gain(
            predictions, self.truth, task="regression", fused_arm=FUSED,
            heads=tuple(predictions), seeds=SEEDS, validation=validation,
            groups=self.groups, draws=200, **kwargs)

    def test_a_head_that_reads_the_fusion_better_has_a_positive_interval(self):
        # The new head and the baseline read one stream equally well; only the fused model
        # differs, which is what I(H) is supposed to isolate.
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 2.0, "attention_pooling": 0.5},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        made = self.run_report(predictions, validation)
        heads = made["heads_report"]
        self.assertGreater(heads["attention_pooling"]["I"], 0)
        self.assertGreater(heads["attention_pooling"]["ci_low"], 0)
        self.assertEqual(heads["textcnn"]["I"], 0.0)
        self.assertEqual((heads["textcnn"]["ci_low"], heads["textcnn"]["ci_high"]), (0.0, 0.0))

    def test_a_head_that_is_better_everywhere_does_not_move_the_gain(self):
        """The plan's generic predictor benefit: a higher score and an unchanged I(H)."""
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 2.0, "attention_pooling": 1.0},
            rna={"textcnn": 3.0, "attention_pooling": 2.0},
            prot={"textcnn": 4.0, "attention_pooling": 3.0})
        heads = self.run_report(predictions, validation)["heads_report"]
        self.assertGreater(heads["attention_pooling"]["scores"][FUSED],
                           heads["textcnn"]["scores"][FUSED])
        self.assertLess(abs(heads["attention_pooling"]["I"]), 0.05)
        self.assertLess(heads["attention_pooling"]["ci_low"], 0)
        self.assertGreater(heads["attention_pooling"]["ci_high"], 0)

    def test_the_reference_arm_is_chosen_on_validation_and_recorded(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 1.5, "attention_pooling": 4.0},
            prot={"textcnn": 4.0, "attention_pooling": 1.5})
        heads = self.run_report(predictions, validation)["heads_report"]
        # Each head's own validation scores decide its reference, so the two differ.
        self.assertEqual(heads["textcnn"]["reference"], RNA)
        self.assertEqual(heads["attention_pooling"]["reference"], PROT)
        self.assertEqual(heads["textcnn"]["scores"][RNA],
                         heads["textcnn"]["scores"][heads["textcnn"]["reference"]])

    def test_the_reference_does_not_move_with_the_test_rows(self):
        """The plan's warning: a maximum taken inside the draw biases Delta upward."""
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 2.01, "attention_pooling": 2.01})
        made = self.run_report(predictions, validation)
        chosen = {head: entry["reference"] for head, entry in made["heads_report"].items()}
        # Validation picks the same arm whatever the test rows do, so a second report on a
        # subset of the rows reports the same reference.
        subset = self.run_report(predictions, validation, rows=np.arange(60))
        self.assertEqual({head: entry["reference"]
                          for head, entry in subset["heads_report"].items()}, chosen)
        self.assertEqual(made["selection"]["selection_seed"], 0)
        self.assertIn("held fixed", made["selection"]["rule"])

    def test_dna_is_reported_beside_the_plans_delta_and_never_inside_it(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 3.0, "attention_pooling": 3.0},
            prot={"textcnn": 4.0, "attention_pooling": 4.0},
            dna={"textcnn": 1.2, "attention_pooling": 1.2})
        made = self.run_report(predictions, validation, exploratory_singles=(DNA,))
        entry = made["heads_report"]["textcnn"]
        self.assertEqual(made["delta_singles"], [RNA, PROT])
        self.assertEqual(entry["reference"], RNA)
        self.assertIn(DNA, entry["scores"])
        # DNA is the strongest single here, so measuring against it gives a smaller gain.
        self.assertEqual(entry["exploratory_reference"], DNA)
        self.assertLess(entry["exploratory_delta"], entry["delta"])
        self.assertIn(DNA, made["exploratory_singles"])

    def test_the_interval_resamples_groups_and_says_how_many(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 2.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        grouped = self.run_report(predictions, validation)
        self.assertEqual(grouped["interval"], {
            "statistic": "I(H) = Delta(H) - Delta(baseline)", "draws": 200, "seed": 0,
            "rows": 120, "groups": 40, "resampled": "groups",
            "seeds": "averaged inside each draw"})
        ungrouped = report.fusion_gain(
            predictions, self.truth, task="regression", fused_arm=FUSED,
            heads=tuple(predictions), seeds=SEEDS, validation=validation, draws=200)
        self.assertEqual(ungrouped["interval"]["groups"], 120)
        self.assertEqual(ungrouped["interval"]["resampled"], "rows")

    def test_the_same_inputs_and_seed_give_the_same_interval(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 2.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        first = self.run_report(predictions, validation)["heads_report"]
        again = self.run_report(predictions, validation)["heads_report"]
        self.assertEqual(first, again)
        moved = self.run_report(predictions, validation, seed=7)["heads_report"]
        self.assertNotEqual(moved["attention_pooling"]["ci_low"],
                            first["attention_pooling"]["ci_low"])
        self.assertEqual(moved["attention_pooling"]["delta"],
                         first["attention_pooling"]["delta"])

    def test_a_missing_arm_or_seed_is_refused_by_name(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        del predictions["attention_pooling"][PROT][2]
        with self.assertRaisesRegex(ValueError, r"attention_pooling/unimodal:prot seeds \[2\]"):
            self.run_report(predictions, validation)
        predictions["attention_pooling"].pop(PROT)
        with self.assertRaisesRegex(ValueError, "attention_pooling/unimodal:prot"):
            self.run_report(predictions, validation)

    def test_a_baseline_outside_the_panel_or_an_unscored_single_is_refused(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        with self.assertRaisesRegex(ValueError, "baseline head 'mean_readout'"):
            self.run_report(predictions, validation, baseline="mean_readout")
        validation["attention_pooling"][RNA][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "no finite seed-0 validation score"):
            self.run_report(predictions, validation)

    def test_predictions_that_do_not_cover_the_test_rows_are_refused(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 1.0, "attention_pooling": 1.0},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        predictions["textcnn"][FUSED][1] = np.zeros(len(self.truth) - 1)
        with self.assertRaisesRegex(ValueError, "do not match the test rows"):
            self.run_report(predictions, validation)

    def test_the_flat_rows_carry_the_reference_and_the_verdict(self):
        predictions, validation = panel(
            self.truth,
            fused={"textcnn": 2.0, "attention_pooling": 0.5},
            rna={"textcnn": 2.0, "attention_pooling": 2.0},
            prot={"textcnn": 3.0, "attention_pooling": 3.0})
        rows = report.gain_rows(self.run_report(predictions, validation))
        self.assertEqual([row["head"] for row in rows], ["textcnn", "attention_pooling"])
        new = next(row for row in rows if row["head"] == "attention_pooling")
        self.assertEqual(new["reference arm"], RNA)
        self.assertEqual(new["resolves"], "above zero")
        self.assertEqual(next(row for row in rows if row["head"] == "textcnn")["resolves"],
                         "includes zero")


if __name__ == "__main__":
    unittest.main()
