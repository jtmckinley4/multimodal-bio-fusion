"""Nine residual gates for three aligned encoders. See README.md for integration.

Run python example_fusion.py --variant all --no-plots for a synthetic check.
The CLI checks shapes and gates. Train inside your own model and training loop.
"""
import argparse
from pathlib import Path

import torch
from torch import nn

from .mgelu_gate import ContextMGELU, FeatureGate, MGELU, LearnableSpline

VARIANTS = ("sigmoid", "gelu", "bounded_mgelu", "mgelu",
            "bounded_context_mgelu", "context_mgelu", "pdf_mgelu",
            "centered_mgelu", "spline")
CONTEXT = ("bounded_context_mgelu", "context_mgelu")
GAUSSIAN = ("bounded_mgelu", "mgelu", *CONTEXT, "pdf_mgelu", "centered_mgelu")


def _activation(variant, width, num_components, kernel_size, num_knots):
    if variant == "sigmoid":
        return nn.Sigmoid()
    if variant == "gelu":
        return nn.GELU()
    if variant == "centered_mgelu":
        return MGELU(num_components, centered=True)
    if variant == "spline":
        return LearnableSpline(num_knots)
    if variant == "pdf_mgelu":
        # Use the density itself, with no GELU or score multiplication.
        return MGELU(num_components, pdf=True)
    if variant in ("bounded_mgelu", "mgelu"):
        return MGELU(num_components, bounded=variant == "bounded_mgelu")
    if variant in CONTEXT:
        return ContextMGELU(width, num_components, kernel_size, mode="weights",
                            bounded=variant == "bounded_context_mgelu")
    raise ValueError(f"Unknown variant {variant!r}. Choose one of {VARIANTS}.")


# MAIN MODEL INTEGRATION
#   from example_fusion import ExampleFusion
# In __init__ after super().__init__(), before building the optimizer:
#   self.fusion = ExampleFusion(
#       {"DNA": dna_dim, "RNA": rna_dim, "Protein": protein_dim},
#       variant=args.variant, num_components=args.num_components,
#       kernel_size=args.kernel_size, num_knots=args.num_knots)
# In forward(), replace the original concatenation:
#   streams = {"DNA": dna, "RNA": rna, "Protein": protein}
#   masks = {"DNA": dna_mask, "RNA": rna_mask, "Protein": protein_mask}
#   fused = self.fusion(streams, masks)
#   output = self.textcnn(fused.transpose(1, 2))  # for channel-first TextCNN
#   return output
class ExampleFusion(nn.Module):
    """One score projection, independent feature gate and residual scale per stream.

    Input features [B,L,D_m] and Boolean valid masks [B,L] share aligned
    indices. Missing features are zeroed before concatenation. Gate values
    use the joint input at the current position. Contextual mixtures also
    use neighboring joint inputs to predict the mixture weights.
    """
    def __init__(self, dims, num_components=3, kernel_size=5, *,
                 variant="context_mgelu", num_knots=9):
        super().__init__()
        if not dims or any(type(d) is not int or d <= 0 for d in dims.values()):
            raise ValueError("dims must map modality names to positive integer widths")
        self.variant = variant
        self.dims = dict(dims)
        self.num_components = num_components
        self.kernel_size = kernel_size
        self.num_knots = num_knots
        width = sum(dims.values())
        # Initialize every common projection BEFORE creating any Conv1d.
        # Reset the same torch seed before each model to match these weights.
        scores = {m: nn.Linear(width, d) for m, d in dims.items()}
        self.gates = nn.ModuleDict({
            m: FeatureGate(scores[m], _activation(variant, width, num_components, kernel_size, num_knots))
            for m in dims
        })
        self.scales = nn.ParameterDict({m: nn.Parameter(torch.zeros(())) for m in dims})

    def config(self):
        """Save with state_dict. Several global gate types share identical state keys."""
        return dict(dims=dict(self.dims), variant=self.variant,
                    num_components=self.num_components, kernel_size=self.kernel_size,
                    num_knots=self.num_knots)

    def forward(self, streams, masks, *, return_gates=False, router_mean=None):
        if set(streams) != set(self.gates) or set(masks) != set(self.gates):
            raise ValueError("streams, masks and dims must have the same keys")
        values = {}
        for m, d in self.dims.items():
            x, valid = streams[m], masks[m]
            if x.ndim != 3 or x.shape[-1] != d or not x.is_floating_point():
                raise ValueError(f"{m} needs a floating [B,L,{d}] tensor")
            if valid.shape != x.shape[:2] or valid.dtype != torch.bool or valid.device != x.device:
                raise ValueError(f"{m} requires a Boolean [B,L] valid mask on the input device")
            values[m] = x.masked_fill(~valid.unsqueeze(-1), 0)
        if len({x.shape[:2] for x in values.values()}) != 1:
            raise ValueError("Align all streams on the same [B,L] grid first")
        joint = torch.cat(list(values.values()), dim=-1)
        # Team control: only the context convolution receives centered features.
        context = None if router_mean is None else joint - router_mean
        parts, raw = [], {}
        for m, gate in self.gates.items():
            update, g = gate(joint, values=values[m], context=context, mask=masks[m], return_gate=True)
            # Identical residual equation for all nine variants.
            parts.append(values[m] + self.scales[m] * update)
            if return_gates:
                raw[m] = g
        fused = torch.cat(parts, dim=-1)
        return (fused, raw) if return_gates else fused


def analyze(model, batches, dataset, study):
    """Capture the six Gaussian variants. Pass the fitted fusion module."""
    if model.variant not in GAUSSIAN:
        raise ValueError("analyze requires a Gaussian variant. Use save_spline for spline.")
    model.eval()
    for batch in batches:
        with study.capture(model.gates, dataset, batch.get("region_id"), batch["valid"]):
            model(batch["streams"], batch["valid"])


def add_fusion_args(parser, *, allow_all=False):
    """Add training flags. Only the synthetic CLI accepts the value 'all'."""
    parser.add_argument("--variant", choices=VARIANTS + (("all",) if allow_all else ()),
                        default="context_mgelu", help="Residual activation (default: context_mgelu)")
    parser.add_argument("--num-components", type=int, default=3,
                        help="K for mixture gates (default: 3, minimum 2 for context)")
    parser.add_argument("--kernel-size", type=int, default=5,
                        help="Positive odd context width (default: 5, use 1 for current token)")
    parser.add_argument("--num-knots", type=int, default=9,
                        help="Spline knot count including endpoints (default: 9, minimum 2)")
    return parser


def demo(variant="context_mgelu", num_components=3, kernel_size=5, out="hook_demo",
         *, seed=23, plots=True, num_knots=9):
    """Synthetic example. Generate identical data before any model-specific draws."""
    from .gate_stats import gate_summary, save_stats
    torch.manual_seed(seed)
    dims = {"DNA": 12, "RNA": 16, "Protein": 8}
    b, length = 6, 60
    pos = torch.arange(length).expand(b,-1)
    region = (pos>=10).long() + (pos>=48).long()
    valid = pos < torch.randint(53,61,(b,1))
    masks = {"DNA":valid, "RNA":valid, "Protein":valid & (region==1)}
    streams = {m:torch.randn(b,length,d) for m,d in dims.items()}
    model = ExampleFusion(dims, num_components, kernel_size, variant=variant, num_knots=num_knots).eval()
    expected = torch.cat([streams[m].masked_fill(~masks[m][...,None], 0)
                          for m in dims], dim=-1)
    with torch.no_grad():
        out_tensor = model(streams, masks)
        torch.testing.assert_close(out_tensor, expected, rtol=0, atol=0)
    rows = gate_summary(model, streams, masks)
    save_stats(rows, Path(out)/"gate_stats.csv")
    count = sum(p.numel() for p in model.parameters())
    print(f"{variant}: synthetic identity passed, shape {tuple(out_tensor.shape)}, "
          f"{count:,} parameters. Output in {out}")
    if variant == "spline" and plots:
        from .visualize_mgelu import save_spline
        save_spline(model, out, dataset="Synthetic example")
    if variant in GAUSSIAN and plots:
        from .visualize_mgelu import GateStudy
        study = GateStudy({0:"5′ UTR",1:"CDS",2:"3′ UTR"})
        batches = [dict(streams=streams,region_id=region,valid=masks)]
        analyze(model,batches,f"Synthetic {variant}",study)
        study.save(out,by="modality",synthetic=True)


if __name__ == "__main__":
    parser = add_fusion_args(argparse.ArgumentParser(
        description="Synthetic residual fusion checks. No fitting or benchmark data."),
        allow_all=True)
    parser.add_argument("--out", help="Output directory (default: hook_demo/<variant>)")
    parser.add_argument("--seed",type=int,default=23,help="Synthetic example seed (default: 23)")
    parser.add_argument("--no-plots",action="store_true",help="Write gate_stats.csv only")
    args = parser.parse_args()
    names = VARIANTS if args.variant=="all" else [args.variant]
    if any(n in CONTEXT for n in names):
        if args.num_components<2 or args.kernel_size<1 or args.kernel_size%2==0:
            parser.error("Context gates require K >= 2 and positive odd kernel size")
    if any(n in GAUSSIAN for n in names) and args.num_components<1:
        parser.error("Gaussian gates require K >= 1")
    if "spline" in names and args.num_knots < 2:
        parser.error("Spline requires at least two knots")
    for name in names:
        out = Path(args.out or "hook_demo")
        if len(names)>1 or args.out is None:
            out = out/name
        demo(name,args.num_components,args.kernel_size,out,seed=args.seed,plots=not args.no_plots,
             num_knots=args.num_knots)
