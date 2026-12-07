"""Checks on the ROBIN table builders: which cells become labels, and how targets group."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import pair_robin, pair_sources  # noqa: E402

SOURCES = ROOT / "Code/stage4/data/robin"
TRACKED = ROOT / "Code/stage4/data/pairs/robin-rna"
TRACKED_SIGNAL = ROOT / "Code/stage4/data/pairs/robin-rna-signal"
# The signal file as downloaded from the ROBIN repository at commit 2174e609.
SIGNAL_SHA256 = "0a9b3c0d6c8918b3c3d66c6d11b939092118581af94ac048734f2e3f743d7945"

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


# The signal behind the matrix above, as (Z_final, Z_score_treated, CV_treated) per screened
# cell. A cell not named here is an ordinary one: a hit sits clear of every bound and a
# non-hit sits near zero. The named cells are the ones the builder has to treat differently.
ORDINARY = {1: (4.0, 3.5, 15.0), 0: (0.5, 0.4, 12.0)}
NAMED = {
    ("KLF6_wt", "c-03"): (5.2, 4.0, 140.0),    # over the threshold, called a non-hit, too noisy
    ("KLF6_wt", "c-04"): (3.5, 1.0, 20.0),     # over the threshold, called a non-hit, quiet
    ("KLF6_wt", "c-05"): (-0.4, -0.2, -35.0),  # mean at or below background: a negative CV
    ("KLF6_wt", "c-06"): (0.2, 0.1, None),     # screened, with no CV recorded
    ("KLF6_mut", "c-01"): (0.1, 0.0, 250.0),   # replicates that disagree about a mean near zero
}


def signal_text(named=NAMED, unscreened=()):
    """The signal file that belongs with ``HITS``, with any cells named differently."""
    lines = HITS.strip().splitlines()
    targets = [column[: -len("_hit")] for column in lines[0].split(",")[2:]]
    header = ["Name", "Smile"]
    for target in targets:
        header += [f"{target}_CV_treated", f"{target}_Z_final", f"{target}_Z_score_treated"]
    rows = [",".join(header)]
    for line in lines[1:]:
        compound, smile, *cells = line.split(",")
        row = [compound, smile]
        for target, cell in zip(targets, cells):
            if cell == "" or (target, compound) in unscreened:
                row += ["", "", ""]
                continue
            z, z_treated, cv = named.get((target, compound), ORDINARY[int(cell)])
            row += ["" if cv is None else str(cv), str(z), str(z_treated)]
        rows.append(",".join(row))
    return "\n".join(rows) + "\n"


class RobinBuilderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        (self.data / "SMM_Sequence_Table_hit_rates.csv").write_text(TARGETS, encoding="utf-8")
        (self.data / "SMM_Target_Hits.csv").write_text(HITS, encoding="utf-8")
        # Both tables rest on the same measurements, so both builders read all three files.
        (self.data / "SMM_Zscore_CV.csv").write_text(signal_text(), encoding="utf-8")

    def test_screened_zeros_are_measured_and_unscreened_cells_are_absent(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        pairs = {(row.left, row.right): (row.label, row.provenance)
                 for row in frame.pairs.itertuples(index=False)}
        # c-02 and c-04 were not screened against TERRA, so neither pair exists at all.
        self.assertNotIn(("TERRA", "c-02"), pairs)
        self.assertNotIn(("TERRA", "c-04"), pairs)
        self.assertEqual(pairs[("TERRA", "c-01")], (1, "measured_positive"))
        self.assertEqual(pairs[("TERRA", "c-03")], (0, "measured_negative"))
        # Seven of the eleven screened non-hits carry a usable measurement; the other four
        # are covered by the negative-pool checks below.
        self.assertEqual(frame.label_provenance_counts(),
                         {"measured_negative": 7, "measured_positive": 5})
        self.assertEqual(frame.construction["unscreened_pairs_excluded"], 2)
        self.assertEqual(frame.construction["screened_pairs"], 16)
        self.assertEqual(frame.construction["sampled_negatives"], 0)

    def test_each_target_contributes_negatives_in_proportion_to_its_own_hits(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=1)
        counts = {}
        for row in frame.pairs.itertuples(index=False):
            entry = counts.setdefault(row.left, [0, 0])
            entry[int(row.label)] += 1
        # KLF6_mut has two hits and so two of its three usable non-hits; TERRA has one of
        # each. KLF6_wt holds only one usable non-hit, so it contributes that one and the
        # next check is where that case is stated.
        self.assertEqual(counts["KLF6_mut"], [2, 2])
        self.assertEqual(counts["TERRA"], [1, 1])
        self.assertEqual(counts["KLF6_wt"], [1, 2])
        self.assertEqual(frame.construction["negatives_per_positive"], 1)
        self.assertEqual(frame.construction["measured_hits"], 5)

    def test_a_target_with_too_few_non_hits_contributes_what_it_has(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=50)
        rows = frame.pairs[frame.pairs["left"] == "KLF6_wt"]
        # Two hits and the one non-hit whose measurement the release would act on.
        self.assertEqual(len(rows), 3)
        self.assertEqual(int((rows["label"] == 0).sum()), 1)
        # Without the reliability limit the same target has all four of its non-hits.
        wider = pair_robin.build_robin_pairs(self.data, negatives_per_positive=50,
                                             reliable_negatives=False)
        self.assertEqual(int((wider.pairs[wider.pairs["left"] == "KLF6_wt"]["label"] == 0).sum()),
                         4)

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


class RobinSignalBuilderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.data = Path(temporary.name)
        (self.data / "SMM_Sequence_Table_hit_rates.csv").write_text(TARGETS, encoding="utf-8")
        (self.data / "SMM_Target_Hits.csv").write_text(HITS, encoding="utf-8")
        (self.data / "SMM_Zscore_CV.csv").write_text(signal_text(), encoding="utf-8")

    def labels(self, frame):
        return {(row.left, row.right): row.label for row in frame.pairs.itertuples(index=False)}

    def test_every_kept_pair_carries_its_z_score_and_is_declared_as_one(self):
        frame = pair_robin.build_robin_signal(self.data)
        labels = self.labels(frame)
        self.assertEqual(frame.name, "robin-rna-signal")
        self.assertEqual(frame.kind, "affinity")
        self.assertEqual((frame.modality("left"), frame.modality("right")), ("rna", "ligand"))
        self.assertEqual(set(frame.pairs["endpoint"]), {"microarray Z-score (Z_final)"})
        self.assertEqual(set(frame.pairs["provenance"]), {"measured_positive"})
        # A hit and a non-hit are both rows, each with the value the array gave.
        self.assertEqual(labels[("TERRA", "c-01")], 4.0)
        self.assertEqual(labels[("TERRA", "c-03")], 0.5)
        self.assertEqual(labels[("KLF6_wt", "c-04")], 3.5)
        # Unscreened cells are absent, exactly as in the hit-call table.
        self.assertNotIn(("TERRA", "c-02"), labels)
        self.assertNotIn(("TERRA", "c-04"), labels)
        self.assertEqual(frame.construction["screened_pairs"], 16)
        self.assertEqual(frame.construction["unscreened_pairs_excluded"], 2)

    def test_only_pairs_the_release_would_act_on_are_kept_and_the_rest_are_counted(self):
        frame = pair_robin.build_robin_signal(self.data)
        labels = self.labels(frame)
        reliability = frame.construction["reliability"]
        self.assertEqual(reliability["cv_limit"], 130.0)
        self.assertIn("the release", reliability["declared_by"])
        self.assertNotIn(("KLF6_wt", "c-03"), labels)     # CV 140, over the limit
        self.assertNotIn(("KLF6_mut", "c-01"), labels)    # CV 250, over the limit
        self.assertNotIn(("KLF6_wt", "c-06"), labels)     # no CV, so it cannot be shown to pass
        # A negative CV is a mean at or below background. The release's own rule excludes it,
        # so keeping it would put a measurement in the table that the screen would not act on.
        self.assertNotIn(("KLF6_wt", "c-05"), labels)
        self.assertEqual((reliability["pairs_removed"], reliability["of_which_cv_missing"],
                          reliability["negative_cv_pairs_removed"], reliability["pairs_kept"]),
                         (4, 1, 1, 12))
        self.assertEqual(len(frame.pairs), 12)
        # The criterion takes more low-signal pairs or more high-signal ones, and says which.
        self.assertAlmostEqual(reliability["mean_label_removed"],
                               (5.2 + 0.2 + 0.1 - 0.4) / 4, places=4)

    def test_every_pair_the_release_calls_a_hit_is_in_the_table(self):
        """The property the recovered limit buys: the calls are a subset of this table."""
        frame = pair_robin.build_robin_signal(self.data)
        calls = frame.construction["hit_calls"]
        self.assertEqual(calls["in_this_table"]["called_hits"], calls["screened"]["called_hits"])

    def test_a_tightened_limit_is_this_projects_and_says_so(self):
        tight = pair_robin.build_robin_signal(self.data, cv_limit=20)
        self.assertNotIn(("KLF6_wt", "c-04"), self.labels(tight))    # CV exactly 20
        self.assertIn(("TERRA", "c-01"), self.labels(tight))         # CV 15
        self.assertEqual(tight.construction["reliability"]["cv_limit"], 20.0)
        self.assertIn("this project", tight.construction["reliability"]["declared_by"])
        # Past the release's own limit the noisy pairs return; a negative or missing CV
        # never does, because neither can be read as a measurement.
        loose = pair_robin.build_robin_signal(self.data, cv_limit=300)
        self.assertEqual(loose.construction["reliability"]["pairs_removed"], 2)
        self.assertIn(("KLF6_wt", "c-03"), self.labels(loose))
        self.assertNotIn(("KLF6_wt", "c-05"), self.labels(loose))
        with self.assertRaisesRegex(ValueError, "limit must be positive"):
            pair_robin.build_robin_signal(self.data, cv_limit=0)

    def test_pairs_over_the_threshold_that_the_release_calls_non_hits_are_counted(self):
        calls = pair_robin.build_robin_signal(self.data).construction["hit_calls"]
        self.assertEqual(calls["screened"], {"called_hits": 5, "at_threshold": 7,
                                             "at_threshold_called_non_hit": 2,
                                             "called_hits_below_threshold": 0})
        # One of the two fails the cap; the other stays, and the two tables disagree on it.
        self.assertEqual(calls["in_this_table"], {"called_hits": 5, "at_threshold": 6,
                                                  "at_threshold_called_non_hit": 1})
        self.assertIn("not published", calls["further_criterion"])
        self.assertEqual(calls["observed_rule"]["screened_pairs_where_rule_and_call_differ"], 0)

    def test_a_call_the_observed_rule_does_not_reproduce_is_counted_not_hidden(self):
        # A quiet pair over both thresholds that the release nevertheless calls a non-hit.
        named = {**NAMED, ("KLF6_wt", "c-04"): (3.5, 3.2, 20.0)}
        (self.data / "SMM_Zscore_CV.csv").write_text(signal_text(named), encoding="utf-8")
        calls = pair_robin.build_robin_signal(self.data).construction["hit_calls"]
        self.assertEqual(calls["observed_rule"]["screened_pairs_where_rule_and_call_differ"], 1)

    def test_both_tables_keep_drop_and_group_the_same_targets(self):
        signal = pair_robin.build_robin_signal(self.data)
        binary = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        self.assertEqual(signal.left_sequences, binary.left_sequences)
        self.assertEqual(signal.dropped_records, binary.dropped_records)
        self.assertEqual({name: signal.group_of("left", name) for name in signal.left_sequences},
                         {name: binary.group_of("left", name) for name in binary.left_sequences})
        self.assertEqual(signal.group_of("left", "KLF6_wt"), signal.group_of("left", "KLF6_mut"))
        dna = pair_robin.build_robin_signal(self.data, biomolecule="DNA")
        self.assertEqual((dna.name, set(dna.pairs["left"])), ("robin-dna-signal", {"KRAS"}))

    def test_the_hit_call_tables_pairs_are_all_present_in_the_signal_table(self):
        signal = pair_robin.build_robin_signal(self.data)
        binary = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        self.assertEqual(pair_robin.call_agreement(signal, binary), {
            "table": "robin-rna", "pairs": 12,
            "hits_absent_from_signal_table": 0,
            "non_hits_absent_from_signal_table": 0,
            # One non-hit reaches the published Z_final threshold; it fails the second
            # Z-score, which is the part of the rule the release does not state.
            "non_hits_at_threshold_in_signal_table": 1})

    def test_non_hits_are_drawn_only_from_measurements_the_release_would_act_on(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9)
        negatives = {(row.left, row.right) for row in frame.pairs.itertuples(index=False)
                     if row.label == 0}
        # KLF6_wt has four screened non-hits and only one usable measurement among them.
        self.assertEqual({right for left, right in negatives if left == "KLF6_wt"}, {"c-04"})
        self.assertEqual(len(frame.pairs), 12)
        pool = frame.construction["negative_pool"]
        self.assertTrue(pool["reliable_only"])
        self.assertIn("recovered", pool["limit"])
        self.assertEqual(pool["screened_non_hits_excluded"], 4)

    def test_the_wider_negative_pool_stays_available_and_records_itself(self):
        frame = pair_robin.build_robin_pairs(self.data, negatives_per_positive=9,
                                             reliable_negatives=False)
        negatives = {(row.left, row.right) for row in frame.pairs.itertuples(index=False)
                     if row.label == 0}
        self.assertEqual({right for left, right in negatives if left == "KLF6_wt"},
                         {"c-03", "c-04", "c-05", "c-06"})
        self.assertEqual(frame.construction["negative_pool"],
                         {"reliable_only": False, "limit": None,
                          "screened_non_hits_excluded": 0})
        self.assertIn("at or below background", frame.note)

    def test_files_that_describe_different_screens_are_refused(self):
        (self.data / "SMM_Zscore_CV.csv").write_text(
            signal_text(unscreened={("KLF6_wt", "c-01")}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagree on which compounds were screened"):
            pair_robin.build_robin_signal(self.data)
        (self.data / "SMM_Zscore_CV.csv").write_text(
            signal_text().replace("c-06,CCF", "c-07,CCF"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different compounds"):
            pair_robin.build_robin_signal(self.data)
        (self.data / "SMM_Zscore_CV.csv").write_text(
            signal_text().replace("TERRA_Z_score_treated", "TERRA_Z_other"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "every target needs"):
            pair_robin.build_robin_signal(self.data)

    def test_the_written_table_reads_back_as_the_same_continuous_table(self):
        frame = pair_robin.build_robin_signal(self.data)
        metadata = pair_sources.write_pair_dataset(frame, self.data / "out")
        stored = pair_sources.read_pair_dataset(self.data / "out")
        self.assertEqual(stored.kind, "affinity")
        self.assertEqual(self.labels(stored), self.labels(frame))
        self.assertEqual(metadata["summary"]["endpoint"], "microarray Z-score (Z_final)")
        self.assertEqual(metadata["construction"]["reliability"]["pairs_removed"], 4)
        self.assertEqual(len(metadata["construction"]["signal_file"]["sha256"]), 64)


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


    @unittest.skipUnless((SOURCES / "SMM_Zscore_CV.csv").is_file() and TRACKED_SIGNAL.is_dir(),
                         "the ROBIN signal file is not here")
    def test_the_tracked_signal_table_rebuilds_from_the_tracked_sources(self):
        self.assertEqual(pair_robin.file_sha256(SOURCES / "SMM_Zscore_CV.csv"), SIGNAL_SHA256)
        rebuilt = pair_robin.build_robin_signal(SOURCES, biomolecule="RNA")
        stored = pair_sources.read_pair_dataset(TRACKED_SIGNAL)
        self.assertEqual(stored.name, rebuilt.name)
        for column in ("left", "right", "provenance", "endpoint"):
            self.assertEqual(stored.pairs[column].tolist(), rebuilt.pairs[column].tolist())
        np.testing.assert_array_equal(stored.pairs["label"].to_numpy(float),
                                      rebuilt.pairs["label"].to_numpy(float))
        self.assertEqual(stored.left_sequences, rebuilt.left_sequences)
        self.assertEqual(stored.right_sequences, rebuilt.right_sequences)
        for side in ("left", "right"):
            self.assertEqual({name: stored.group_of(side, name)
                              for name in stored.sequences(side)},
                             {name: rebuilt.group_of(side, name)
                              for name in rebuilt.sequences(side)})
        recorded = json.loads((TRACKED_SIGNAL / "dataset.json").read_text(encoding="utf-8"))
        hit_call_table = recorded["construction"]["hit_calls"].pop("hit_call_table")
        self.assertEqual(recorded["construction"], rebuilt.construction)
        self.assertEqual(hit_call_table, pair_robin.call_agreement(
            rebuilt, pair_robin.build_robin_pairs(SOURCES, biomolecule="RNA")))

    @unittest.skipUnless(TRACKED_SIGNAL.is_dir() and TRACKED.is_dir(),
                         "the built tables are not here")
    def test_the_tracked_signal_table_shares_its_targets_and_keeps_every_called_hit(self):
        signal = pair_sources.read_pair_dataset(TRACKED_SIGNAL)
        binary = pair_sources.read_pair_dataset(TRACKED)
        self.assertEqual(signal.kind, "affinity")
        self.assertEqual(signal.left_sequences, binary.left_sequences)
        self.assertEqual({name: signal.group_of("left", name) for name in signal.left_sequences},
                         {name: binary.group_of("left", name) for name in binary.left_sequences})
        agreement = pair_robin.call_agreement(signal, binary)
        # Both tables keep the measurements the release would act on, so every pair of the
        # hit-call table is in the signal table and a model can be fitted to either without
        # being asked to rank a pair the other one dropped.
        self.assertEqual(agreement["hits_absent_from_signal_table"], 0)
        self.assertEqual(agreement["non_hits_absent_from_signal_table"], 0)
        recorded = json.loads((TRACKED_SIGNAL / "dataset.json").read_text(encoding="utf-8"))
        calls = recorded["construction"]["hit_calls"]
        self.assertGreater(calls["in_this_table"]["at_threshold_called_non_hit"], 0)
        self.assertEqual(calls["observed_rule"]["screened_pairs_where_rule_and_call_differ"], 0)
        self.assertLess(max(len(text) for text in signal.right_sequences.values()), 510)


if __name__ == "__main__":
    unittest.main()
