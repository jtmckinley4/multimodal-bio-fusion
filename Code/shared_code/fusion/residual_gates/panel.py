"""Full-width residual gates on BioLangFusion's aligned coding positions."""
from functools import partial

import torch
from torch import nn

from .example_fusion import ExampleFusion, VARIANTS

BENCHMARKS = ("ecoli_proteins", "cov_vac_degradation", "fungal_expression", "mrna_stability")
PRIORITY = ("masked_concat", "gelu", "mgelu", "context_mgelu", "spline")
PANEL = PRIORITY + tuple(v for v in VARIANTS if v not in PRIORITY)
# Keep the historical 600-wide gelu_gate and concat identifiers untouched.
DESIGNS = {v: "residual_v1_" + v + ("_j9" if v == "spline" else
           "_k3_w5" if "context" in v else "_k3" if "mgelu" in v else "") for v in PANEL}
CENTERED = "mean_centered_context_mgelu"
DESIGNS[CENTERED] = "residual_v1_mean_centered_context_mgelu_k3_w5"
MODELS = PANEL + (CENTERED,)
ORDER = ("dna", "rna", "prot")


def result_folder(benchmark_dir, variant):
    """Preserve the original Newton run-inputs.json and checkpoint namespace."""
    return benchmark_dir / "router-centering" if variant == CENTERED else benchmark_dir


def aligned(grid, mask):
    """All three streams cover the same coding positions after CodonGrid."""
    return {m: grid[m] for m in ORDER}, {m: mask for m in ORDER}


class RouterCenter(nn.Module):
    """Position-weighted training means for the Equation 1 grid."""

    def __init__(self, dims):
        super().__init__()
        self.register_buffer("dna_by_tap", torch.zeros(2, dims["dna"]))
        self.register_buffer("coverage", torch.zeros(()))
        self.register_buffer("fixed_mean", torch.zeros(dims["rna"] + dims["prot"]))
        self.register_buffer("positions", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def prepare(self, streams, grid, batch_size):
        """Read training rows once without advancing the shuffled loader or model RNG."""
        from .. import blf
        from ..codon_grid import BLF_RESOLUTIONS

        if grid.tconv_setting != "equation" or grid.resolutions != BLF_RESOLUTIONS:
            raise ValueError("Router centering requires the original Equation 1 codon grid")
        device = self.positions.device
        sums = torch.zeros_like(self.dna_by_tap, dtype=torch.float64)
        fixed = torch.zeros_like(self.fixed_mean, dtype=torch.float64)
        count = covered = 0
        batches = blf.loader(streams, "train", batch_size=batch_size, shuffle=False)
        # Even an unshuffled DataLoader draws a worker seed.
        batches.generator = torch.Generator().manual_seed(0)
        for batch in batches:
            batch = batch.to(device)
            n = batch.codons
            target = int(n.max())
            valid = torch.arange(target, device=device)[None, :] < n[:, None]
            values = [grid.place(m, batch.streams[m], target, None) for m in ("rna", "prot")]
            fixed.add_(torch.cat(values, -1)[valid].sum(0, dtype=torch.float64))
            # Token j generates codons 2j and 2j+1. Count only retained outputs.
            dna = batch.streams["dna"]
            j = torch.arange(dna.size(1), device=device)[None, :]
            for tap in range(2):
                keep = (j < batch.tokens["dna"][:, None]) & (2*j + tap < n[:, None])
                sums[tap].add_(dna[keep].sum(0, dtype=torch.float64))
                covered += int(keep.sum())
            count += int(n.sum())
        if not count or not torch.isfinite(sums).all() or not torch.isfinite(fixed).all():
            raise ValueError("Missing or nonfinite training context")
        self.dna_by_tap.copy_(sums / count)
        self.coverage.fill_(covered / count)
        self.fixed_mean.copy_(fixed / count)
        self.positions.fill_(count)

    def forward(self, grid):
        """Apply current DNA weights to the training statistics, including bias."""
        if not self.positions.item():
            raise ValueError("Prepare router means on training rows first")
        up = grid.dna_upsample
        dna = torch.einsum("ti,iot->o", self.dna_by_tap, up.weight)
        return torch.cat((dna + self.coverage * up.bias, self.fixed_mean))


class ResidualFusion(nn.Module):
    """Expose Mina's concatenated width to TextCNN. No joining projection."""
    retain_validation = True

    def __init__(self, widths, *, variant, out_width=None):
        super().__init__()
        if variant not in MODELS or set(widths) != set(ORDER):
            raise ValueError("Expected a registered residual gate and DNA, RNA, protein widths")
        self.variant = variant
        dims = {m: widths[m] for m in ORDER}
        self.out_width = sum(dims.values())
        self.router_center = RouterCenter(dims) if variant == CENTERED else None
        self.layer = None
        if variant != "masked_concat":
            # A dedicated CPU stream keeps common scores identical and leaves the
            # next draw for TextCNN unchanged even when a gate adds convolutions.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(torch.initial_seed() ^ 0x47415445)
                activation = "context_mgelu" if variant == CENTERED else variant
                self.layer = ExampleFusion(dims, variant=activation, num_components=3,
                                           kernel_size=5, num_knots=9)

    def forward(self, grid, mask, *, router_mean=None):
        streams, valid = aligned(grid, mask)
        if self.layer is None:
            joined = torch.cat(list(streams.values()), -1)
            return joined.masked_fill(~mask[..., None], 0.), {}
        if self.router_center is not None and router_mean is None:
            raise ValueError("Centered context requires a training mean")
        return self.layer(streams, valid, router_mean=router_mean), {}


# These full-width heads do not implement the 600-wide shared-head contract.
RESIDUAL_HEADS = {name: partial(ResidualFusion, variant=v) for v, name in DESIGNS.items()}
