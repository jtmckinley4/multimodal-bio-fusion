"""Apply the Section 9 equations or the pinned estimator to fixed token grids or sequence means."""

import hashlib
from pathlib import Path

import torch
from torch import nn

from .model import Predictor
from .flat_regbn import Projection, normalized

REVISION = "38db2fa7abb8269f64b0001a087a334e05f7de0f"
HASHES = {
    "RegBN.py": "939c122d431d4b56fa658191e3e1f7f989f5f625fda18f03f09296323790f03f",
    "RegBN_kwargs.py": "d1b97061d9635d28ecf703c2804adf4a8f73a50455c69e2bd0557f61c9a292c0",
}


def estimator(directory):
    """Verify both upstream files before loading. Allow CPU tests of the CUDA-only source."""
    for name, expected in HASHES.items():
        raw = (Path(directory) / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"RegBN {REVISION} required: {name} differs")
        if name == "RegBN.py":
            source = raw.decode("utf8")
    source = source.replace('f"cuda:{gpu}"', "gpu").replace(".get_device()", ".device")
    # Both ~True and ~False are truthy in the pinned revision. Preserve the
    # upstream zero-lambda fallback while making its frequency observable.
    source = source.replace(
        "if (~not_found) and (len(W_plus) > 0):",
        "self.fallbacks = getattr(self, 'fallbacks', 0) + int(not_found)\n"
        "            if len(W_plus) > 0:",
    )
    # R3 needs the actual training map, which differs from the stored inference map.
    source = source.replace(
        "f_mapped2g = torch.mm",
        "self.batch_map = W_hat.detach()\n        f_mapped2g = torch.mm",
    )
    namespace = {"__name__": "pinned_regbn"}
    exec(compile(source, str(Path(directory) / "RegBN.py"), "exec"), namespace)
    return namespace["RegBN"]


def matrix_bytes(widths, anchor, lengths):
    """FP32 projection storage alone, excluding gradients, solver and checkpoints."""
    if set(lengths) != set(widths) or any(
        type(v) is not int or v < 1 for v in lengths.values()
    ):
        raise ValueError("Supply one fixed positive length per stream")
    return (
        4
        * lengths[anchor]
        * widths[anchor]
        * sum(d * lengths[m] for m, d in widths.items() if m != anchor)
    )


def fixed_grid(rows, key, length):
    # The upstream one-dimensional LayerNorm expects channels before positions.
    if any(len(r[key]) > length for r in rows):
        raise ValueError(
            "RegBN grid too short. Truncation would change the comparison."
        )
    return torch.stack(
        [
            torch.nn.functional.pad(r[key].detach().T, (0, length - len(r[key])))
            for r in rows
        ]
    )


class Redundancy(nn.Module):
    def __init__(
        self,
        widths,
        outputs,
        arm,
        anchor,
        source=None,
        seed=0,
        lengths=None,
        max_bytes=512 * 1024**2,
        *, cohort=None, regbn_update="mina",
    ):
        super().__init__()
        if arm not in ("R0", "R1", "R2", "R3") or anchor not in widths:
            raise ValueError("Specify the RegBN arm and conditioning stream")
        self.anchor, self.arm = anchor, arm
        if regbn_update != "mina" and (cohort is None or arm not in ("R2", "R3")):
            raise ValueError("The optional projection update requires flattened R2 or R3")
        self.lengths = lengths
        self.cohort = cohort
        if cohort is not None:
            if not lengths:
                raise ValueError("Mina RegBN requires fixed grid lengths")
            self.positions = {int(i): j for j, i in enumerate(cohort.indices["train"])}
            self.register_buffer("basis", None, persistent=False)
        if lengths is not None:
            required = matrix_bytes(widths, anchor, lengths)
            if cohort is None and required > max_bytes:
                raise ValueError(
                    f"RegBN maps alone require {required:,} bytes. Limit {max_bytes:,}. No fallback or truncation."
                )
        self.predict = Predictor(
            {anchor: widths[anchor]} if arm == "R0" else widths, outputs, "D" in widths
        )
        self.filters = nn.ModuleDict()
        if arm in ("R2", "R3"):
            regbn = estimator(source) if cohort is None else None
            rng = torch.Generator().manual_seed(seed)
            for m, d in widths.items():
                if m == anchor:
                    continue
                if cohort is not None:
                    self.filters[m] = Projection(len(self.positions), d * lengths[m], max_bytes, regbn_update)
                else:
                    self.filters[m] = regbn(
                        gpu="cpu",
                        f_num_channels=d,
                        g_num_channels=widths[anchor],
                        f_layer_dim=[lengths[m]] if lengths else [],
                        g_layer_dim=[lengths[anchor]] if lengths else [],
                        normalize_input=True,
                        normalize_output=False,
                        affine=False,
                    )
                d *= lengths[m] if lengths else 1
                gdim = widths[anchor] * (lengths[anchor] if lengths else 1)
                self.register_buffer(
                    "input_perm" + m, torch.randperm(gdim, generator=rng)
                )
                self.register_buffer(
                    "input_sign" + m,
                    torch.randint(2, (gdim,), generator=rng).float() * 2 - 1,
                )
                self.register_buffer("perm" + m, torch.randperm(d, generator=rng))
                self.register_buffer(
                    "sign" + m, torch.randint(2, (d,), generator=rng).float() * 2 - 1
                )

    @torch.no_grad()
    def conditioning_basis(self, like):
        # Rebuild only from the checked training cohort after loading a checkpoint.
        # Both target streams share this read-only basis. Never use evaluation rows.
        if self.basis is None:
            basis = like.new_empty(len(self.positions), like[0].numel())
            ids = list(self.positions)
            for start in range(0, len(ids), 32):
                batch = [self.cohort.row(i) for i in ids[start:start + 32]]
                grid = fixed_grid(batch, self.anchor, self.lengths[self.anchor])
                basis[start:start + len(batch)] = normalized(grid.to(like))
            self.basis = basis
        return self.basis

    def forward(self, rows, *, epoch=0, steps=1, ids=None, lr=None):
        adjusted = [dict(x) for x in rows]
        for m, solver in self.filters.items():
            f, g = [
                fixed_grid(rows, n, self.lengths[n])
                if self.lengths
                else torch.stack([row[n].detach().mean(0) for row in rows])
                for n in (m, self.anchor)
            ]
            raw = g.flatten(1)
            if self.arm == "R3":
                raw = raw[:, getattr(self, "input_perm" + m)] * getattr(self, "input_sign" + m)
            if self.cohort is not None:
                indices = None
                if self.training:
                    if lr is None or ids is None or len(ids) != len(rows):
                        raise ValueError("Training requires row IDs and current learning rate")
                    indices = torch.tensor([self.positions[int(i)] for i in ids], device=g.device)
                mapped = solver.project(raw, self.conditioning_basis(g), indices, f, lr, epoch=epoch)
            else:
                residual, _ = solver(
                    f, g, is_training=self.training, n_epoch=epoch, steps_per_epoch=steps
                )
                if solver.is_nan_ or not torch.isfinite(residual).all():
                    raise FloatingPointError("RegBN solve failed")
                mapped = raw @ solver.batch_map if self.arm == "R3" else (f - residual).detach().flatten(1)
                del solver.batch_map
            if self.arm == "R3":
                mapped = mapped[:, getattr(self, "perm" + m)] * getattr(self, "sign" + m)
            if not torch.isfinite(mapped).all():
                raise FloatingPointError("RegBN projection is nonfinite")
            removed = mapped.reshape_as(f)
            for row, shift in zip(adjusted, removed):
                row[m] = row[m] - (shift.T[: len(row[m])] if self.lengths else shift)
        return self.predict(adjusted), [[] for _ in rows]
