"""Check the interleaved Mamba variants for the pair tasks on small tensors."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shared_code.fusion import pair_models, pair_study, pair_variants as PV  # noqa: E402

WIDTHS = {"left": 10, "right": 7}


def pair(batch=2, left=9, right=6, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (torch.randn(batch, left, WIDTHS["left"], generator=generator),
            torch.randn(batch, right, WIDTHS["right"], generator=generator),
            torch.ones(batch, left, dtype=torch.bool), torch.ones(batch, right, dtype=torch.bool))


def build(key):
    arm, settings = pair_study.arm_of(key)
    torch.manual_seed(0)
    return pair_models.build(arm, WIDTHS, **settings).eval()


class RegistrationTests(unittest.TestCase):
    def test_the_four_keys_resolve_and_the_required_panel_is_unchanged(self):
        self.assertEqual(PV.KEYS, ("interleaved_mamba__right_left", "interleaved_mamba__state64",
                                   "interleaved_mamba__layers3", "interleaved_mamba__attended"))
        self.assertEqual(len(pair_study.panel_keys()), 6)
        for key in PV.KEYS:
            self.assertEqual(pair_study.arm_of(key), PV.VARIANTS[key])

    def test_each_variant_changes_the_one_setting_it_names(self):
        base = build("interleaved_mamba")
        self.assertEqual(build("interleaved_mamba__right_left").order, ("right", "left"))
        self.assertEqual(base.order, ("left", "right"))
        state = lambda model: {block.d_state for layer in model.layers for block in layer}  # noqa: E731
        self.assertEqual((state(base), state(build("interleaved_mamba__state64"))), ({16}, {64}))
        self.assertEqual((len(base.layers), len(build("interleaved_mamba__layers3").layers)), (2, 3))
        attended = build("interleaved_mamba__attended")
        self.assertIsInstance(attended, PV.AttendedInterleavedMamba)
        self.assertEqual(state(attended), {16})
        self.assertEqual(len(attended.layers), 2)


class AttendedTests(unittest.TestCase):
    def test_every_variant_scores_one_value_per_pair(self):
        for key in PV.KEYS:
            with torch.no_grad():
                score, _ = build(key)(*pair())
            self.assertEqual(tuple(score.shape), (2,), key)
            self.assertTrue(bool(torch.isfinite(score).all()), key)

    def test_the_attention_step_lets_a_token_read_the_other_molecule_before_the_scan(self):
        left, right, left_mask, right_mask = pair(batch=1)
        moved = right.clone()
        moved[:, 3] += 5.0
        with torch.no_grad():
            plain = build("interleaved_mamba")
            a, _ = plain.join(left, right, left_mask, right_mask)
            b, _ = plain.join(left, moved, left_mask, right_mask)
            attended = build("interleaved_mamba__attended")
            c, _ = attended.join(left, right, left_mask, right_mask)
            d, _ = attended.join(left, moved, left_mask, right_mask)
        # The first nine joined tokens are the left molecule's.
        self.assertEqual(float((a[:, :9] - b[:, :9]).abs().max()), 0.0)
        self.assertGreater(float((c[:, :9] - d[:, :9]).abs().max()), 1e-6)

    def test_padding_on_either_side_cannot_change_a_pair_s_score(self):
        model = build("interleaved_mamba__attended")
        left, right, left_mask, right_mask = pair(batch=1, left=5, right=4)
        padded_left = torch.cat([left, torch.randn(1, 3, WIDTHS["left"])], dim=1)
        padded_right = torch.cat([right, torch.randn(1, 2, WIDTHS["right"])], dim=1)
        wide_left = torch.cat([left_mask, torch.zeros(1, 3, dtype=torch.bool)], dim=1)
        wide_right = torch.cat([right_mask, torch.zeros(1, 2, dtype=torch.bool)], dim=1)
        with torch.no_grad():
            alone, _ = model(left, right, left_mask, right_mask)
            beside, _ = model(padded_left, padded_right, wide_left, wide_right)
        self.assertLess(float((alone - beside).abs().max()), 1e-5)


class TrainingAndRecipeTests(unittest.TestCase):
    def test_every_variant_trains_through_the_shared_pair_trainer(self):
        import test_pair_training as base
        from shared_code.fusion import pair_tasks, pair_training
        frame, embeddings = base.matched_task()
        split = pair_tasks.disjoint_split(frame, held_out="left", seed=0)
        for key in PV.KEYS:
            arm, settings = pair_study.arm_of(key)
            record = pair_training.fit(arm, frame, split, embeddings, base.config(max_epochs=2),
                                       device="cpu", model_kwargs=settings, log=None)
            self.assertEqual(record["arm"], arm, key)
            self.assertEqual(len(record["test_score"]), len(record["test_truth"]), key)

    def test_the_recipe_schedules_the_rna_and_protein_table_and_packages_what_it_imports(self):
        import csv
        import importlib.util
        root = Path(__file__).resolve().parents[1]
        recipe = root / "execution/arcc/pair_variants"

        def load(name):
            spec = importlib.util.spec_from_file_location(f"pair_variants_{name[:-3]}", recipe / name)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

        runtime, prepare = load("run_pair_variants.py"), load("package_spec.py")
        with (recipe / "batches.tsv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        self.assertCountEqual(
            [(row["table"], row["held_out"], int(row["seed"]), int(row["fits"])) for row in rows],
            [("npinter-matched", split, seed, len(PV.KEYS))
             for split in runtime.SPLITS for seed in runtime.SEEDS])
        self.assertEqual(runtime.TABLES, prepare.TABLES)
        self.assertEqual(runtime.batch_row(recipe, 0), ("npinter-matched", "left", 0))
        self.assertIn("Code/shared_code/fusion/pair_variants.py", prepare.SHARED)
        sources = prepare._sources()
        # The recorded table identity is the partner-table recipe's own file.
        self.assertEqual(sources["execution/arcc/pair_tables/input-identity.json"],
                         "input-identity.json")
        for source in sources:
            self.assertTrue((root / source).is_file(), source)


if __name__ == "__main__":
    unittest.main()
