"""Compare the batched implementation with Mina's unedited December 18 files."""

import copy
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np  # noqa: F401  Import before torch on Windows.
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.fusion.selective import model, training  # noqa: E402
from shared_code.fusion.selective_routing_reference import section4_fusion as ref  # noqa: E402

# Stage 0 imports its sibling by the file name used in the supplied archive.
with patch.dict(sys.modules, section4_fusion=ref):
    from shared_code.fusion.selective_routing_reference.stage0_anchored import Stage0


def matched(arm, outputs=1, anchor="R"):
    torch.manual_seed(52)
    anchored = arm in model.STAGE0
    widths = {"D": 5, "R": 6, "P": 4} if anchored else {"R": 6, "P": 4}
    row = {
        m: torch.randn(10 if arm == "D" and m == "R" else 7, w)
        for m, w in widths.items()
    }
    net = model.Fusion(widths, outputs, arm, anchor=anchor, dr=4, da=3, target=3)
    if anchored:
        source = Stage0(
            widths, anchor, torch.nn.Identity(), out_dim=outputs, dr=4, da=3
        )
        pairs = source.correctors
    else:
        source = ref.Section4(widths, dr=4, da=3, head=copy.deepcopy(net.predict.head))
        pairs = source.pairs
    layers = (
        []
        if arm in ("T2", "T5")
        else [
            (net.project, source.P),
            (net.query, source.WQ),
            (net.key, source.WK),
            (net.null, source.w0),
        ]
    )
    for (m, n), layer in net.attn.items():
        other = pairs[f"{m}__{n}"]
        layers.extend(
            [
                (layer.q, other.Wq),
                (layer.k, other.Wk),
                (layer.v, other.Wv),
                (layer.out, other.h if anchored else other.Wo),
            ]
        )
    for layer, original in layers:
        layer.load_state_dict(original.state_dict())
    return net, source, ref.Sample(row), layers


def fixed_draw(logits, tau, hard, dim):
    # Broadcast the same noise over individual and batched queries.
    noise = torch.linspace(-2, 2, logits.size(-1))
    soft = ((logits + noise) / tau).softmax(dim)
    return F.one_hot(soft.argmax(dim), logits.size(-1)).to(soft) + (
        soft - soft.detach()
    )


class ReferenceTests(unittest.TestCase):
    def test_mixed_routes_and_checkpoint(self):
        """Check actual partner identities and NULL decisions after validation and reload."""
        for arm in ("T3", "D"):
            net, source, sample, _ = matched(arm)
            source.eval()
            data = SimpleNamespace(
                indices={"train": [0], "val": [1]},
                row=lambda _: sample.x,
                outputs=1,
            )
            cfg = training.Settings("R", 0, 1, 1, 0.001, target=3, dr=4, da=3)
            trial = training.Trial(data, cfg, "cpu")
            trial.calibrate(net)
            offset, _ = source.calibrate_null_offset([sample], target=3)
            self.assertAlmostEqual(net.offset.item(), offset, places=6)
            base = torch.tensor([0.75])
            kw = {"y_anchor": base} if arm == "T3" else {}
            expected, routes = source.forward_one(sample, target=3, **kw)
            choices = [partner for _, partner in routes.values()]
            self.assertIn(None, choices)
            self.assertTrue(any(p is not None for p in choices))
            saved = io.BytesIO()
            torch.save(net.state_dict(), saved)
            saved.seek(0)
            restored = trial.build(arm).eval()
            restored.load_state_dict(torch.load(saved, weights_only=True))
            self.assertTrue(torch.equal(net.offset, restored.offset))
            for candidate in (net, restored):
                actual, logs = candidate([sample.x], bases=[base])
                self.assertEqual([s[3][0] if s[3] else None for s in logs[0]], choices)
                torch.testing.assert_close(actual[0], expected, rtol=1e-5, atol=1e-7)

    def test_ties(self):
        """Equal scores prefer NULL, then the first partner in reference order."""
        for arm in ("T3", "D"):
            net, source, sample, _ = matched(arm)
            net.eval()
            source.eval()
            base = torch.tensor([0.75])
            kw = {"y_anchor": base} if arm == "T3" else {}
            with torch.no_grad():
                net.query.weight.zero_()
                source.WQ.weight.zero_()
            for offset in (0.0, -1.0):
                net.offset.fill_(offset)
                source.null_infer_offset.fill_(offset)
                expected, routes = source.forward_one(sample, target=3, **kw)
                actual, logs = net([sample.x], bases=[base])
                self.assertTrue(
                    all(idx == int(offset < 0) for idx, _ in routes.values())
                )
                self.assertEqual(
                    [s[3] for s in logs[0]],
                    [[p] if p else [] for _, p in routes.values()],
                )
                torch.testing.assert_close(actual[0], expected, rtol=1e-5, atol=1e-7)

    def test_three_class_anchor_controls(self):
        """Compare three raw logits, including the position shuffle used for T4."""
        base = torch.tensor([0.75, -0.4, 0.1])
        for arm, mode in (
            ("T2", "global"),
            ("T3", "selective"),
            ("T4", "selective"),
            ("T5", "dense"),
        ):
            net, source, sample, _ = matched(arm, outputs=3, anchor="P")
            net.eval()
            source.eval()
            net.offset.fill_(-10.0)
            source.null_infer_offset.fill_(-10.0)
            expected, _ = source.forward_one(
                sample, target=3, mode=mode, aux_shuffle=arm == "T4", y_anchor=base
            )
            data = SimpleNamespace(indices={"train": [0]}, row=lambda _: sample.x)
            cfg = training.Settings("P", 0, 1, 1, 0.001, target=3)
            trial = training.Trial(data, cfg, "cpu")
            trial.anchor_cache[0] = base
            actual, _ = trial.forward(net, [0], "train")
            torch.testing.assert_close(actual[0], expected, rtol=1e-5, atol=1e-7)
            disabled, _ = trial.forward(net, [0], "train", force=True)
            self.assertTrue(torch.equal(disabled[0], base))

    def test_validation_scores_and_threshold(self):
        """Batching must preserve the scores used to calibrate NULL on validation."""
        for arm in ("D", "T3"):
            net, source, sample, _ = matched(arm)
            net.eval()
            spans = {m: model.partition(len(x), 3) for m, x in sample.x.items()}
            margins, mass = [], []
            net.transform(
                net.normalize(sample.x),
                spans,
                1.0,
                None,
                margins=margins,
                null_mass=mass,
            )
            scores = source.block_scores(sample, target=3)
            expected = torch.stack([p.max() - r for r, p in scores])
            torch.testing.assert_close(torch.cat(margins), expected)
            offset, rate = source.calibrate_null_offset([sample], target=3)
            probabilities = torch.cat(mass).tolist()
            actual = sum(probabilities) / len(probabilities)
            self.assertAlmostEqual(actual, rate, places=6)
            self.assertAlmostEqual(
                training.calibrate(margins, actual).item(), offset, places=6
            )

    def test_quantile(self):
        """A nearest-rate rule would choose four NULLs at 42% instead of five."""
        for arm in ("D", "T3"):
            _, source, _, _ = matched(arm)
            margins = torch.arange(10.0)
            source.block_scores = lambda sample: [
                (torch.tensor(0.0), x[None]) for x in margins
            ]
            for rate in (0.0, 0.4, 0.42, 1.0):
                offset, _ = source.calibrate_null_offset([None], rate)
                self.assertEqual(training.calibrate([margins], rate).item(), offset)
                if rate == 0.42:
                    self.assertEqual(int((margins <= offset).sum()), 5)

    def test_forward_and_gradients(self):
        """Check both predictions and learning signals with the same routing noise.

        Matching forward outputs alone could hide a detached router. A fixed
        draw tests differentiation through the route, not sampling frequencies.
        """
        for arm in ("D", "T3"):
            net, source, sample, layers = matched(arm)
            base = torch.tensor([0.75])
            kwargs = {"y_anchor": base} if arm == "T3" else {}
            for offset in (-10.0, 10.0, None):
                net.train(offset is None)
                source.train(offset is None)
                if offset is not None:
                    net.offset.fill_(offset)
                    source.null_infer_offset.fill_(offset)
                with patch.object(F, "gumbel_softmax", fixed_draw):
                    expected, _ = source.forward_one(
                        sample, target=3, tau=0.7, **kwargs
                    )
                    actual, _ = net([sample.x], bases=[base], tau=0.7)
                torch.testing.assert_close(actual[0], expected, rtol=1e-5, atol=1e-7)
            actual.sum().backward()
            expected.sum().backward()
            for layer, original in layers:
                for name, a in layer.named_parameters():
                    b = original.get_parameter(name)
                    self.assertIsNotNone(a.grad)
                    torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
