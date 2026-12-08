"""Check the logit form of the anchor correction on small arrays and one tiny E. coli-like fit."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from shared_code.fusion import logit_correction as LC  # noqa: E402


class SplitTests(unittest.TestCase):
    def setUp(self):
        # Twelve groups, the first three with two rows each.
        self.groups = np.array([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11])
        self.rows = np.arange(len(self.groups))

    def test_folds_keep_identical_sequences_together_and_cover_every_row(self):
        folds = LC.fold_of_rows(self.groups, self.rows, n_folds=5, seed=0)
        self.assertEqual(set(folds.tolist()), set(range(5)))
        for group in np.unique(self.groups):
            self.assertEqual(len(set(folds[self.groups == group].tolist())), 1)
        self.assertTrue(np.array_equal(folds, LC.fold_of_rows(self.groups, self.rows, 5, seed=0)))
        with self.assertRaisesRegex(ValueError, "cannot fill"):
            LC.fold_of_rows(self.groups, self.rows[:4], n_folds=5)

    def test_stopping_rows_take_whole_groups_and_leave_the_rest(self):
        fit, stop = LC.stopping_split(self.groups, self.rows, fraction=0.25, seed=1)
        self.assertEqual(sorted(np.concatenate([fit, stop]).tolist()), self.rows.tolist())
        self.assertFalse(set(self.groups[fit].tolist()) & set(self.groups[stop].tolist()))
        self.assertGreater(len(stop), 0)

    def test_a_shuffled_row_never_keeps_its_own_inputs(self):
        donors = LC.shuffled_donors(self.rows, seed=3)
        self.assertEqual(sorted(donors.values()), self.rows.tolist())
        self.assertTrue(all(receiver != donor for receiver, donor in donors.items()))

    def test_auxiliary_sets_leave_the_anchor_out(self):
        self.assertEqual(LC.auxiliary_sets("prot"), (("dna",), ("rna",), ("dna", "rna")))
        self.assertEqual(LC.auxiliary_sets("rna"), (("dna",), ("prot",), ("dna", "prot")))


class CorrectionTests(unittest.TestCase):
    def test_the_corrector_adds_its_logits_to_the_fixed_anchor_logits(self):
        torch.manual_seed(0)
        widths = {"dna": 6, "rna": 5, "prot": 4}
        resolutions = {"dna": "kmer", "rna": "nucleotide", "prot": "codon"}
        model = LC.Corrector(widths, resolutions, ("rna",), 3, channels=3, tconv="equation").eval()
        batch = LC.OffsetBatch({"rna": torch.randn(2, 12, 5)}, {"rna": torch.tensor([12, 9])},
                               torch.tensor([4, 3]), torch.tensor([0, 2]),
                               torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 4.0]]))
        with torch.no_grad():
            corrected, correction = model(batch), model.correction(batch)
            moved = LC.OffsetBatch(batch.streams, batch.tokens, batch.codons, batch.labels,
                                   batch.offsets + 10.0)
            shifted = model(moved)
        self.assertTrue(torch.allclose(corrected, batch.offsets + correction))
        self.assertTrue(torch.allclose(shifted - corrected, torch.full_like(corrected, 10.0)))

    def test_the_paired_gain_is_zero_for_one_model_and_counts_groups(self):
        truth = np.array([0, 1, 2, 0, 1, 2])
        right = np.eye(3)[truth]
        wrong = np.eye(3)[(truth + 1) % 3]
        same = LC.paired_gain(truth, [right, right], [right, right], draws=50)
        self.assertEqual((same["difference"], same["ci_low"], same["ci_high"]), (0.0, 0.0, 0.0))
        gain = LC.paired_gain(truth, [right, wrong], [wrong, wrong], groups=[0, 0, 1, 1, 2, 2], draws=50)
        self.assertEqual((gain["first"], gain["second"], gain["difference"]), (0.5, 0.0, 0.5))
        self.assertEqual(gain["groups"], 3)


if __name__ == "__main__":
    unittest.main()
