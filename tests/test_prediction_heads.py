"""Checks for the replacement prediction heads, on invented streams."""

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "Code"))

from shared_code.fusion import prediction_heads as heads  # noqa: E402
from shared_code.fusion.textcnn import TextCNN  # noqa: E402


def stream(batch=4, positions=12, width=20, lengths=(12, 9, 5, 2), seed=0):
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(batch, positions, width, generator=generator)
    mask = torch.arange(positions).unsqueeze(0) < torch.tensor(lengths).unsqueeze(1)
    return x, mask


class PredictionHeadTests(unittest.TestCase):
    def test_max_pooling_with_relu_is_the_published_textcnn(self):
        x, mask = stream()
        torch.manual_seed(3)
        published = TextCNN(20, 3, channels=7).eval()
        torch.manual_seed(3)
        rebuilt = heads.PooledTextCNN(20, 3, channels=7).eval()
        self.assertTrue(torch.equal(published(x, mask), rebuilt(x, mask)))

    def test_every_head_returns_one_row_per_sequence_and_ignores_padding(self):
        # Rows at least as long as the widest kernel: a shorter row keeps one convolution
        # window that reaches into padding, which the trainer always supplies as zeros.
        x, mask = stream(lengths=(12, 9, 6, 5))
        changed = x.clone()
        changed[~mask] = 1000.0                      # only padded positions differ
        for name in heads.HEADS:
            with self.subTest(head=name):
                torch.manual_seed(0)
                head = heads.make_head(name, 20, 3, channels=6).eval()
                first = head(x, mask)
                self.assertEqual(tuple(first.shape), (4, 3))
                self.assertTrue(torch.isfinite(first).all())
                self.assertTrue(torch.allclose(first, head(changed, mask), atol=1e-5))

    def test_mean_pooling_averages_real_convolution_outputs(self):
        # One channel, kernel 3, all weights one: each output is the sum of three inputs.
        head = heads.PooledTextCNN(1, 1, kernel_sizes=(3,), channels=1, pooling="mean",
                                   dropout=0.0).eval()
        with torch.no_grad():
            head.convs[0].weight.fill_(1.0)
            head.convs[0].bias.zero_()
            head.output.weight.fill_(1.0)
            head.output.bias.zero_()
        x = torch.tensor([[1.0, 2.0, 3.0, 4.0, 100.0]]).unsqueeze(-1)
        mask = torch.tensor([[True, True, True, True, False]])
        # Real windows: (1, 2, 3) and (2, 3, 4), sums 6 and 9, mean 7.5.
        self.assertAlmostEqual(head(x, mask).item(), 7.5, places=5)

    def test_mean_readout_uses_the_masked_mean(self):
        x = torch.tensor([[[2.0], [4.0], [50.0]]])
        mask = torch.tensor([[True, True, False]])
        self.assertAlmostEqual(heads.masked_mean(x, mask).item(), 3.0, places=6)

    def test_matched_sizes_reproduce_the_plan(self):
        # The plan's figures for a fused width of 600 and 100 channels: 720,601 parameters,
        # and hidden sizes 260, 246 and 224 for one, two and four queries with the block,
        # 439, 371 and 300 without it, and 251 for four queries without the mean skip.
        target = heads.parameter_count(TextCNN(600, 1, channels=100))
        self.assertEqual(target, 720_601)
        expected = {(1, True, True): 260, (2, True, True): 246, (4, True, True): 224,
                    (1, False, True): 439, (2, False, True): 371, (4, False, True): 300,
                    (4, True, False): 251}
        for (queries, block, skip), hidden in expected.items():
            with self.subTest(queries=queries, block=block, skip=skip):
                make = lambda h: heads.AttentionPoolingHead(
                    600, 1, h, queries=queries, block=block, mean_skip=skip)
                self.assertEqual(heads.matched_hidden(make, target), hidden)

    def test_named_heads_are_close_to_the_textcnn_in_size(self):
        target = heads.parameter_count(TextCNN(600, 1, channels=100))
        for name in ("mean_readout", "attention_pooling", "attention_pooling_plain"):
            with self.subTest(head=name):
                count = heads.parameter_count(heads.make_head(name, 600, 1, channels=100))
                self.assertLess(abs(count - target) / target, 0.01)

    def test_a_query_reads_real_positions_only(self):
        torch.manual_seed(0)
        head = heads.AttentionPoolingHead(8, 1, 16, queries=2, block=False).eval()
        x, mask = stream(batch=2, positions=6, width=8, lengths=(6, 3))
        shortened = (x[1:, :3], mask[1:, :3])
        self.assertTrue(torch.allclose(head(x, mask)[1], head(*shortened)[0], atol=1e-5))

    def test_replacing_a_head_keeps_width_and_outputs_and_rejects_unknown_names(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = TextCNN(32, 3, channels=10)

        model = heads.replace_head(Model(), "attention_pooling", channels=10)
        x, mask = stream(width=32)
        self.assertEqual(tuple(model.head(x, mask).shape), (4, 3))
        self.assertEqual(model.prediction_head, "attention_pooling")
        with self.assertRaises(ValueError):
            heads.replace_head(Model(), "unknown")
        with self.assertRaises(ValueError):
            heads.replace_head(torch.nn.Module(), "mean_readout")

    def test_gradients_reach_every_trainable_parameter(self):
        x, mask = stream()
        for name in heads.HEADS:
            with self.subTest(head=name):
                head = heads.make_head(name, 20, 1, channels=6)
                head(x, mask).sum().backward()
                missing = [n for n, p in head.named_parameters() if p.grad is None]
                self.assertEqual(missing, [])


class NonCompetingVariantTests(unittest.TestCase):
    """The plan's non-competing ablation: independent sigmoids instead of the softmax."""

    def build(self, competing, hidden=64):
        torch.manual_seed(3)
        return heads.AttentionPoolingHead(48, 1, hidden, queries=4, block=False,
                                          competing=competing).eval()

    def test_it_is_registered_as_an_h5_ablation_at_the_plans_matched_size(self):
        self.assertIn("attention_pooling_sigmoid", heads.H5_ABLATIONS)
        self.assertEqual(heads.HEADS["attention_pooling_sigmoid"][0], "H5")
        built = heads.make_head("attention_pooling_sigmoid", 600, 1, 100)
        plain = heads.make_head("attention_pooling_plain", 600, 1, 100)
        # One thing changes against the plain softmax form: its size is the plan's 300 too.
        self.assertEqual(built.hidden, 300)
        self.assertEqual(built.hidden, plain.hidden)
        self.assertEqual(heads.parameter_count(built), heads.parameter_count(plain))
        self.assertFalse(built.competing)
        self.assertTrue(plain.competing)

    def test_the_two_rules_differ_on_the_same_weights(self):
        tokens = torch.randn(1, 6, 48, generator=torch.Generator().manual_seed(0))
        mask = torch.ones(1, 6, dtype=torch.bool)
        competing, independent = self.build(True), self.build(False)
        self.assertFalse(torch.allclose(competing(tokens, mask), independent(tokens, mask)))

    def test_the_summary_is_a_mean_so_padding_cannot_change_a_prediction(self):
        """Without dividing by the real-position count, a padded row would differ."""
        core = torch.randn(1, 6, 48, generator=torch.Generator().manual_seed(0))
        head = self.build(False)
        short = head(core, torch.ones(1, 6, dtype=torch.bool))
        padded = torch.cat([core, torch.randn(1, 14, 48)], dim=1)
        mask = torch.zeros(1, 20, dtype=torch.bool)
        mask[0, :6] = True
        torch.testing.assert_close(head(padded, mask), short, rtol=1e-5, atol=1e-6)

    def test_the_set_transformer_block_cannot_be_used_without_competition(self):
        with self.assertRaisesRegex(ValueError, "cannot be used with competing=False"):
            heads.AttentionPoolingHead(48, 1, 64, block=True, competing=False)

    def test_its_attention_spread_is_recorded_like_the_others(self):
        head = self.build(False)
        head.collect_attention = True
        head(torch.randn(2, 10, 48), torch.ones(2, 10, dtype=torch.bool))
        spread = head.last_attention
        self.assertEqual(spread["per_query_normalized_entropy"].shape, (2, 4))
        self.assertTrue(all(0.0 <= value <= 1.0 for value in spread["normalized_entropy"]))


class AttentionSpreadTests(unittest.TestCase):
    """The plan asks for the attention entropy per sequence beside the scores."""

    def head(self, block=True):
        torch.manual_seed(0)
        return heads.AttentionPoolingHead(64, 1, 72, queries=4, block=block).eval()

    def batch(self):
        torch.manual_seed(1)
        mask = torch.ones(3, 20, dtype=torch.bool)
        mask[1, 5:] = False
        mask[2, 1:] = False
        return torch.randn(3, 20, 64), mask

    def test_collecting_the_diagnostic_does_not_change_the_prediction(self):
        for block in (True, False):
            head, (x, mask) = self.head(block), self.batch()
            self.assertIsNone(head.last_attention)
            plain = head(x, mask)
            head.collect_attention = True
            torch.testing.assert_close(head(x, mask), plain, rtol=1e-4, atol=1e-5)
            self.assertIsNotNone(head.last_attention)

    def test_a_collapsed_distribution_scores_zero_and_a_uniform_one_scores_one(self):
        weights = torch.zeros(2, 1, 10)
        weights[0, 0, 0] = 1.0        # every bit of the weight on one position
        weights[1, 0, :] = 0.1        # spread evenly over ten
        spread = heads.attention_spread(weights, torch.ones(2, 10, dtype=torch.bool))
        self.assertAlmostEqual(float(spread["normalized_entropy"][0]), 0.0, places=6)
        self.assertAlmostEqual(float(spread["normalized_entropy"][1]), 1.0, places=6)
        self.assertAlmostEqual(float(spread["top_weight"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(spread["top_weight"][1]), 0.1, places=6)

    def test_padding_carries_no_weight_and_the_length_is_the_real_one(self):
        weights = torch.full((1, 1, 8), 0.125)
        mask = torch.zeros(1, 8, dtype=torch.bool)
        mask[0, :4] = True
        spread = heads.attention_spread(weights, mask)
        # Four real positions sharing the weight evenly is uniform over four, not over eight.
        self.assertAlmostEqual(float(spread["normalized_entropy"][0]), 1.0, places=6)
        self.assertAlmostEqual(float(spread["top_weight"][0]), 0.25, places=6)
        self.assertEqual(int(spread["real_positions"][0]), 4)

    def test_one_real_position_has_no_spread_to_measure(self):
        weights = torch.zeros(1, 2, 5)
        weights[0, :, 0] = 1.0
        mask = torch.zeros(1, 5, dtype=torch.bool)
        mask[0, 0] = True
        spread = heads.attention_spread(weights, mask)
        self.assertEqual(float(spread["normalized_entropy"][0]), 1.0)
        self.assertEqual(int(spread["real_positions"][0]), 1)

    def test_the_block_form_averages_its_heads_and_reports_every_query(self):
        head, (x, mask) = self.head(block=True), self.batch()
        head.collect_attention = True
        head(x, mask)
        spread = head.last_attention
        self.assertEqual(spread["per_query_normalized_entropy"].shape, (3, 4))
        self.assertEqual(spread["normalized_entropy"].shape, (3,))
        # An untrained head has not learned where to look, so it looks nearly everywhere.
        self.assertGreater(float(spread["normalized_entropy"][0]), 0.9)
        self.assertAlmostEqual(float(spread["top_weight"][2]), 1.0, places=6)

    def test_weights_of_the_wrong_shape_are_refused(self):
        with self.assertRaisesRegex(ValueError, "rows, queries, positions"):
            heads.attention_spread(torch.ones(2, 10),
                                              torch.ones(2, 10, dtype=torch.bool))


if __name__ == "__main__":
    unittest.main()
