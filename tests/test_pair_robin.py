"""Checks on the ROBIN table builder: which cells become labels, and how targets group."""

from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import pair_robin, pair_sources  # noqa: E402

SOURCES = ROOT / "Code/stage4/data/robin"
TRACKED = ROOT / "Code/stage4/data/pairs/robin-rna"

# Four targets: two RNA variants of one another, one RNA that stands alone, one DNA. The
# fifth carries a methylated base written the way the release writes it.
TARGETS = """Nucleic Acid Target,Biomolecule Type,Structure Type,Sequence (5' to 3'),Hit Rate,Selective Hit Rate
KLF6_wt,RNA,Hairpin,GCUGGCAAUCACGUGCCAGC,0.3,0.07
KLF6_mut,RNA,Hairpin,GCUGGCAAUCACAUGCCAGC,0.37,0.11
TERRA,RNA,G-quadruplex,GGGUUAGGGU,0.54,0.05
KRAS,DNA,G-quadruplex,AGGGCGGTGTGGGAAGAGGG,0.53,0.11
RRE2B_MeA,RNA,Hairpin,UGGGCGCAG(m6A)CGGUACA,0.96,0.39
"""

# Six compounds, giving five RNA hits and eleven screened RNA non-hits once the methylated
# target is dropped. Every cell against the KLF6 pair is screened; TERRA leaves two
# unscreened; KRAS has one hit and five screened non-hits.
HITS = """Name,Smile,KLF6_wt_hit,KLF6_mut_hit,TERRA_hit,KRAS_hit,RRE2B_MeA_hit
c-01,CCO,1,0,1,0,1
c-02,CCN,1,1,,0,0
c-03,CCC,0,0,0,1,0
c-04,CCCl,0,0,,0,0
c-05,CCBr,0,1,0,0,0
c-06,CCF,0,0,0,0,1
"""


class RobinBuilderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        (self.data / "SMM_Sequence_Table_hit_rates.csv").write_text(TARGETS, encoding="utf-8")
        (self.data / "SMM_Target_Hits.csv").write_text(HITS, encoding="utf-8")

    def test_screened_zeros_are_measured_and_unscreened_cells_are_absent(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        pairs = {(row.left, row.right): (row.label, row.provenance)
                 for row in frame.pairs.itertuples(index=False)}
        # c-02 and c-04 were not screened against TERRA, so neither pair exists at all.
        self.assertNotIn(("TERRA", "c-02"), pairs)
        self.assertNotIn(("TERRA", "c-04"), pairs)
        self.assertEqual(pairs[("TERRA", "c-01")], (1, "measured_positive"))
        self.assertEqual(pairs[("TERRA", "c-03")], (0, "measured_negative"))
        self.assertEqual(frame.label_provenance_counts(),
                         {"measured_negative": 11, "measured_positive": 5})
        self.assertEqual(frame.construction["unscreened_pairs_excluded"], 2)
        self.assertEqual(frame.construction["screened_pairs"], 16)
        self.assertEqual(frame.construction["sampled_negatives"], 0)

    def test_each_target_contributes_negatives_in_proportion_to_its_own_hits(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=1)
        counts = {}
        for row in frame.pairs.itertuples(index=False):
            entry = counts.setdefault(row.left, [0, 0])
            entry[int(row.label)] += 1
        # KLF6_wt has two hits and so two of its four non-hits; TERRA has one of each.
        self.assertEqual(counts["KLF6_wt"], [2, 2])
        self.assertEqual(counts["TERRA"], [1, 1])
        self.assertEqual(frame.construction["negatives_per_positive"], 1)
        self.assertEqual(frame.construction["measured_hits"], 5)

    def test_a_target_with_too_few_non_hits_contributes_what_it_has(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=50)
        rows = frame.pairs[frame.pairs["left"] == "KLF6_wt"]
        self.assertEqual(len(rows), 6)
        self.assertEqual(int((rows["label"] == 0).sum()), 4)

    def test_the_sampling_seed_decides_which_non_hits_are_kept(self):
        def negatives(seed):
            frame = pair_robin.build_robin_pairs(self.data, seed=seed)
            chosen = frame.pairs[frame.pairs["label"] == 0]
            return sorted(zip(chosen["left"], chosen["right"]))

        self.assertEqual(negatives(0), negatives(0))
        self.assertNotEqual(negatives(0), negatives(7))

    def test_variants_of_one_target_share_a_group_and_others_stand_alone(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        self.assertEqual(frame.group_of("left", "KLF6_wt"), frame.group_of("left", "KLF6_mut"))
        self.assertNotEqual(frame.group_of("left", "KLF6_wt"), frame.group_of("left", "TERRA"))
        self.assertEqual(pair_robin.group_name("BCL_XL_SS"), "BCL_XL")
        self.assertEqual(pair_robin.group_name("MYC_Pu22"), "MYC_Pu22")

    def test_an_unreadable_sequence_is_dropped_and_named_rather_than_repaired(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        self.assertNotIn("RRE2B_MeA", frame.left_sequences)
        self.assertNotIn("RRE2B_MeA", set(frame.pairs["left"]))
        self.assertEqual(len(frame.dropped_records), 1)
        self.assertIn("RRE2B_MeA", frame.dropped_records[0])
        self.assertEqual(frame.construction["targets_screened"], 4)
        self.assertEqual(frame.construction["targets_kept"], 3)

    def test_the_dna_table_holds_only_dna_targets_and_declares_that_alphabet(self):
        frame = pair_robin.build_robin_pairs(self.data, biomolecule="DNA",
                                             negatives_per_positive=9)
        self.assertEqual(frame.name, "robin-dna")
        self.assertEqual(set(frame.pairs["left"]), {"KRAS"})
        self.assertEqual((frame.modality("left"), frame.modality("right")), ("dna", "ligand"))
        self.assertNotIn("U", frame.left_sequences["KRAS"])
        self.assertEqual(frame.left_sequences["KRAS"], "AGGGCGGTGTGGGAAGAGGG")

    def test_rna_sequences_are_read_as_rna_and_ligands_as_their_smiles(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        self.assertEqual(frame.left_sequences["TERRA"], "GGGUUAGGGU")
        self.assertEqual(frame.right_sequences["c-01"], "CCO")
        self.assertEqual((frame.modality("left"), frame.modality("right")), ("rna", "ligand"))

    def test_an_empty_table_or_a_missing_column_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "biomolecule must be"):
            pair_robin.build_robin_pairs(self.data, biomolecule="PROTEIN")
        with self.assertRaisesRegex(ValueError, "no negatives"):
            pair_robin.build_robin_pairs(self.data, negatives_per_positive=0)
        broken = self.data / "broken"
        broken.mkdir()
        (broken / "SMM_Sequence_Table_hit_rates.csv").write_text(
            "Nucleic Acid Target,Biomolecule Type\nKRAS,DNA\n", encoding="utf-8")
        (broken / "SMM_Target_Hits.csv").write_text(HITS, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "missing"):
            pair_robin.build_robin_pairs(broken)


class TrackedRobinTableTests(unittest.TestCase):
    """The tracked table is what Newton stages, so it has to come back from its sources."""

    @unittest.skipUnless(SOURCES.is_dir() and TRACKED.is_dir(), "ROBIN sources are not here")
    def test_the_tracked_table_rebuilds_from_the_tracked_sources(self):
        rebuilt = pair_robin.build_robin_pairs(SOURCES, biomolecule="RNA",
                                               negatives_per_positive=1, seed=0)
        stored = pair_sources.read_pair_dataset(TRACKED)
        self.assertEqual(stored.name, rebuilt.name)
        self.assertEqual(stored.pairs.shape, rebuilt.pairs.shape)
        for column in ("left", "right", "label", "provenance"):
            self.assertEqual(stored.pairs[column].tolist(), rebuilt.pairs[column].tolist())
        self.assertEqual(stored.left_sequences, rebuilt.left_sequences)
        self.assertEqual(stored.right_sequences, rebuilt.right_sequences)
        for side in ("left", "right"):
            self.assertEqual({name: stored.group_of(side, name)
                              for name in stored.sequences(side)},
                             {name: rebuilt.group_of(side, name)
                              for name in rebuilt.sequences(side)})

    @unittest.skipUnless(TRACKED.is_dir(), "the built table is not here")
    def test_the_tracked_table_carries_measured_negatives_and_no_sampled_ones(self):
        frame = pair_sources.read_pair_dataset(TRACKED)
        counts = frame.label_provenance_counts()
        self.assertEqual(set(counts), {"measured_positive", "measured_negative"})
        self.assertEqual(counts["measured_positive"], counts["measured_negative"])
        self.assertEqual(frame.kind, "binding")
        self.assertEqual((frame.modality("left"), frame.modality("right")), ("rna", "ligand"))
        # Every target is far short of the 1,022-token content limit the recipe reads under.
        self.assertLess(max(len(text) for text in frame.left_sequences.values()), 1022)


if __name__ == "__main__":
    unittest.main()
