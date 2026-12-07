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


if __name__ == "__main__":
    unittest.main()
