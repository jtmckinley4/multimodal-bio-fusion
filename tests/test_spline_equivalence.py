"""Compare grouped knot gradients with Mina's direct indexing on synthetic inputs."""
import copy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np  # Load before torch on Windows.
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))
from shared_code.fusion import train
from shared_code.fusion.residual_gates import mgelu_gate as gates, panel


def direct(heights, left):
    return heights[left], heights[left + 1]


class SplineEquivalence(unittest.TestCase):
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])

    def test_endpoints_and_tail(self):
        # Right-hand segment at interior knots, constant tails outside the domain.
        m = gates.LearnableSpline(3).double()
        with torch.no_grad():
            m.raw_heights.copy_(torch.tensor([0., .5, -.25]).double().atanh())
        x = torch.tensor([-4., -3., -1.5, 0., 1.5, 3., 4.], dtype=torch.double, requires_grad=True)
        y = m(x)
        torch.testing.assert_close(y, x.new_tensor([0., 0., .25, .5, .125, -.25, -.25]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, x.new_tensor([0., 1/6, 1/6, -.25, -.25, -.25, 0.]))

    def test_scores_and_gradients(self):
        torch.manual_seed(46)
        for device in self.devices:
            for j in (2, 9, 17):
                m = gates.LearnableSpline(j).double().to(device)
                with torch.no_grad():
                    m.raw_heights.normal_()
                for n in (127, 128, 129, 1025):
                    x = torch.randn(n, 2, device=device, dtype=torch.double).T
                    x[0, :3*j] = torch.cat([m.knots + d for d in (-1e-8, 0., 1e-8)])
                    x.requires_grad_()
                    w = torch.randn_like(x)
                    with patch.object(gates, "_spline_endpoints", direct):
                        ref = m(x)
                    actual = m(x)
                    torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                    args = (x, m.raw_heights)
                    torch.testing.assert_close(torch.autograd.grad(actual, args, w),
                                               torch.autograd.grad(ref, args, w), atol=1e-12, rtol=1e-12)
                    with torch.no_grad():
                        torch.testing.assert_close(m(x), ref, rtol=0, atol=0)

    def test_masked_fusion_and_adam(self):
        cfg = train.TrainConfig()
        dims = dict(dna=16, rna=24, prot=12)
        for device in self.devices:
            torch.manual_seed(46)
            model = panel.ResidualFusion(dims, variant="spline").to(device)
            # Nonzero scales exercise the spline on the first backward pass.
            with torch.no_grad():
                for scale in model.layer.scales.values():
                    scale.fill_(.35)
                for gate in model.layer.gates.values():
                    gate.activation.raw_heights.normal_()
            ref = copy.deepcopy(model)
            mask = torch.arange(37, device=device)[None, :] < torch.tensor(
                [[37], [29], [1], [0]], device=device)
            grid = {k: torch.randn(4, 37, d, device=device).masked_fill(
                ~mask[..., None], float("nan")).requires_grad_() for k, d in dims.items()}
            target = torch.randn(4, 37, sum(dims.values()), device=device)

            def step(layer):
                inputs = {k: v.detach().requires_grad_() for k, v in grid.items()}
                opt = torch.optim.Adam(layer.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
                y, _ = layer(inputs, mask)
                (y - target).square().mean().backward()
                opt.step()
                return y.detach(), [v.grad for v in inputs.values()], opt.state_dict()["state"]

            with patch.object(gates, "_spline_endpoints", direct):
                y0, dx0, state0 = step(ref)
            y, dx, state = step(model)
            self.assertTrue(torch.isfinite(y).all() and not y[~mask].count_nonzero())
            torch.testing.assert_close(y, y0, rtol=0, atol=0)
            torch.testing.assert_close(dx, dx0, rtol=0, atol=0)
            for p, q in zip(model.parameters(), ref.parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=1e-8, rtol=1e-5)
                torch.testing.assert_close(p, q, atol=1e-7, rtol=0)
            for gate in model.layer.gates.values():
                self.assertGreater(gate.activation.raw_heights.grad.abs().max().item(), 0)
            torch.testing.assert_close(state, state0, atol=1e-9, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
