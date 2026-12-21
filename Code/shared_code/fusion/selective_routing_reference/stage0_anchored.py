"""Stage 0: anchored selective correction (Section 1.2).

    y_hat = y_hat_anchor + (1/K) * sum_k  g_k * Delta_k
    Delta_k = h( CrossAttn( B_a^k , B_n^j ) )

The anchor encoder and its prediction head are frozen, so when every block
routes to NULL the output is the anchor prediction bit-exactly. Only the
router, the block correctors and h are trained.

Requires section4_fusion.py beside it (partitions, Sample, align_cds).

    python stage0_anchored.py          # offline self-test, synthetic tensors

Arms, as named in Section 1.2:
    T0  mode="anchor"                       frozen anchor alone
    T1  (not here) the Section 4 model with force_null=True, i.e. concatenation
    T2  mode="global"                       one correction for the whole sequence
    T3  mode="selective"                    the proposal
    T4  mode="selective", aux_shuffle=True  matched-information control
    T5  mode="dense"                        every g_k forced to 1
"""

import math
import warnings

import torch
from torch import nn
from torch.nn import functional as F

from section4_fusion import (Sample, align_cds, check_spans, temperature,  # noqa: F401
                             uniform)


class BlockCorrector(nn.Module):
    """One ordered (anchor, auxiliary) pair mapped straight to output space."""

    def __init__(self, d_anchor, d_aux, da, out_dim):
        super().__init__()
        self.Wq = nn.Linear(d_anchor, da, bias=False)
        self.Wk = nn.Linear(d_aux, da, bias=False)
        self.Wv = nn.Linear(d_aux, da, bias=False)
        self.h = nn.Linear(da, out_dim)
        nn.init.normal_(self.h.weight, std=1e-3)
        nn.init.zeros_(self.h.bias)

    def forward(self, block, partner):
        Q, K, V = self.Wq(block), self.Wk(partner), self.Wv(partner)
        attended = (Q @ K.T / math.sqrt(Q.size(-1))).softmax(dim=-1) @ V
        return self.h(attended.mean(0))          # [out_dim]


class Stage0(nn.Module):
    """Anchored selective correction over blocks of the anchor stream."""

    def __init__(self, widths, anchor, anchor_head, out_dim=1, dr=64, da=128):
        super().__init__()
        if anchor not in widths or len(widths) < 2:
            raise ValueError("Need the anchor and at least one auxiliary stream")
        if min(dr, da, out_dim, *widths.values()) <= 0:
            raise ValueError("Widths, dr, da and out_dim must be positive")
        self.anchor = anchor
        self.aux = tuple(m for m in widths if m != anchor)
        self.mods = (anchor,) + self.aux
        self.widths = dict(widths)
        self.out_dim = out_dim
        self.LN = nn.ModuleDict({m: nn.LayerNorm(widths[m], eps=1e-5,
                                                 elementwise_affine=False)
                                 for m in self.mods})
        # Frozen: the guarantee is a property of the model class, not of training.
        self.anchor_head = anchor_head
        self.anchor_head.requires_grad_(False)
        self.anchor_head.eval()
        self.P = nn.ModuleDict({m: nn.Linear(widths[m], dr, bias=False) for m in self.mods})
        self.WQ = nn.Linear(2 * dr, dr, bias=False)
        self.WK = nn.Linear(2 * dr, dr, bias=False)
        self.w0 = nn.Linear(2 * dr, 1)
        nn.init.zeros_(self.w0.weight)
        nn.init.zeros_(self.w0.bias)
        self.correctors = nn.ModuleDict({
            f"{anchor}__{n}": BlockCorrector(widths[anchor], widths[n], da, out_dim)
            for n in self.aux})
        self.register_buffer("null_infer_offset", torch.tensor(float("nan")))
        self._warned = False

    def train(self, mode=True):
        super().train(mode)
        self.anchor_head.eval()          # never leaves evaluation mode
        return self

    # ---- pieces --------------------------------------------------------
    def normalize(self, sample):
        x = sample.x
        if set(x) != set(self.mods) or any(x[m].ndim != 2 or not len(x[m])
                                           or x[m].size(1) != self.widths[m] for m in self.mods):
            raise ValueError("Expected one [T, d_m] matrix per configured modality")
        lengths = {len(x[m]) for m in self.mods}
        if len(lengths) != 1:
            raise ValueError("Stage 0 uses the shared codon grid: equal lengths required")
        return {m: self.LN[m](x[m].detach().to(self.WQ.weight)) for m in self.mods}

    def anchor_prediction(self, sample):
        """Cache this per record: it never changes during training."""
        with torch.no_grad():
            return self.anchor_head(self.normalize(sample)[self.anchor]).reshape(self.out_dim)

    def _summary(self, m, block):
        u = self.P[m](block)
        return torch.cat([u.mean(0), u.amax(0)])

    def _infer_offset(self, J):
        c = float(self.null_infer_offset)
        if math.isnan(c):
            if not self._warned:
                warnings.warn(
                    "Routing is uncalibrated: inference falls back to +log J, which typically "
                    "selects NULL for every block and makes this arm identical to T0. Call "
                    "calibrate_null_offset() on validation data first.",
                    RuntimeWarning, stacklevel=3)
                self._warned = True
            return math.log(J)
        return c

    # ---- forward -------------------------------------------------------
    def forward_one(self, sample, target=32, policy="P1", tau=1.0,
                    mode="selective", aux_shuffle=False, y_anchor=None):
        if mode not in ("anchor", "global", "selective", "dense"):
            raise ValueError("mode must be anchor, global, selective or dense")
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("Temperature must be positive and finite")
        Z = self.normalize(sample)
        base = self.anchor_prediction(sample) if y_anchor is None else y_anchor.reshape(self.out_dim)
        if mode == "anchor":
            return base, {}

        aux = dict(Z)
        if aux_shuffle:  # T4: real features, pairing destroyed
            g = torch.Generator(device="cpu").manual_seed(int(Z[self.anchor].shape[0]))
            for n in self.aux:
                aux[n] = Z[n][torch.randperm(len(Z[n]), generator=g)]

        if mode == "global":  # T2: one correction for the whole sequence
            total = sum(self.correctors[f"{self.anchor}__{n}"](Z[self.anchor], aux[n])
                        for n in self.aux)
            return base + total / len(self.aux), {"global": (1, None)}

        spans = sample.blocks(target, policy)
        check_spans(spans, len(Z[self.anchor]))
        blocks = {m: [Z[m][s:e] for s, e in spans] for m in self.mods}
        blocks[self.anchor] = [Z[self.anchor][s:e] for s, e in spans]
        aux_blocks = {n: [aux[n][s:e] for s, e in spans] for n in self.aux}
        summ_a = [self._summary(self.anchor, b) for b in blocks[self.anchor]]
        summ_n = {n: [self._summary(n, b) for b in aux_blocks[n]] for n in self.aux}

        cands = [(n, j) for n in self.aux for j in range(len(aux_blocks[n]))]
        J, K = len(cands), len(spans)
        if J == 0:
            return base, {}

        correction, routes = base.new_zeros(self.out_dim), {}
        for k in range(K):
            def delta(n, j):
                return self.correctors[f"{self.anchor}__{n}"](
                    blocks[self.anchor][k], aux_blocks[n][j])

            if mode == "dense":  # T5: no selection, every block corrected
                correction = correction + sum(delta(n, j) for n, j in cands) / len(cands)
                routes[k] = (1, None)
                continue

            query = self.WQ(summ_a[k])
            keys = self.WK(torch.stack([summ_n[n][j] for n, j in cands]))
            partner = keys @ query / math.sqrt(query.numel())
            null_raw = self.w0(summ_a[k]).reshape(())
            if self.training:
                logits = torch.cat([(null_raw + math.log(J))[None], partner])
                a = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
                stack = torch.stack([correction.new_zeros(self.out_dim)]
                                    + [delta(n, j) for n, j in cands])
                correction = correction + (a[:, None] * stack).sum(0)
                idx = int(a.detach().argmax())
            else:
                logits = torch.cat([(null_raw + self._infer_offset(J))[None], partner])
                idx = int(logits.argmax())
                if idx:
                    correction = correction + delta(*cands[idx - 1])
            routes[k] = (idx, None if idx == 0 else cands[idx - 1])
        return base + correction / K, routes

    def forward(self, samples, **kw):
        out = [self.forward_one(s, **kw) for s in samples]
        if not out:
            raise ValueError("Empty batch")
        pred, logs = zip(*out)
        return torch.stack(pred), list(logs)

    # ---- diagnostics ---------------------------------------------------
    @torch.no_grad()
    def block_scores(self, sample, target=32, policy="P1"):
        was = self.training
        self.eval()
        try:
            Z = self.normalize(sample)
            spans = sample.blocks(target, policy)
            check_spans(spans, len(Z[self.anchor]))
            summ_a = [self._summary(self.anchor, Z[self.anchor][s:e]) for s, e in spans]
            summ_n = {n: [self._summary(n, Z[n][s:e]) for s, e in spans] for n in self.aux}
            cands = [(n, j) for n in self.aux for j in range(len(spans))]
            out = []
            for k in range(len(spans)):
                query = self.WQ(summ_a[k])
                keys = self.WK(torch.stack([summ_n[n][j] for n, j in cands]))
                out.append((self.w0(summ_a[k]).reshape(()),
                            keys @ query / math.sqrt(query.numel())))
        finally:
            self.train(was)
        return out

    @torch.no_grad()
    def null_rate(self, samples, mode="eval", **kw):
        """eval: argmax with the current offset. train: exact Gumbel-max NULL mass."""
        if mode not in ("eval", "train"):
            raise ValueError("mode must be 'eval' or 'train'")
        hits = total = 0.0
        for s in samples:
            for null_raw, partner in self.block_scores(s, **kw):
                J = partner.numel()
                if mode == "eval":
                    hits += float(null_raw + self._infer_offset(J) >= partner.max())
                else:
                    hits += float(torch.cat([(null_raw + math.log(J))[None],
                                             partner]).softmax(0)[0])
                total += 1
        if not total:
            raise ValueError("No routable blocks")
        return hits / total

    @torch.no_grad()
    def calibrate_null_offset(self, samples, target_rate=None, **kw):
        """Match inference routing to training routing. Validation data only."""
        recs = [r for s in samples for r in self.block_scores(s, **kw)]
        if not recs:
            raise ValueError("No routable blocks")
        if target_rate is None:
            target_rate = sum(
                float(torch.cat([(r0 + math.log(p.numel()))[None], p]).softmax(0)[0])
                for r0, p in recs) / len(recs)
        if not 0.0 <= target_rate <= 1.0:
            raise ValueError("target_rate must lie in [0, 1]")
        margins = torch.tensor([float(p.max() - r0) for r0, p in recs]).sort().values
        if target_rate <= 0.0:
            offset = float(margins[0]) - 1.0
        else:
            idx = min(len(margins), max(1, math.ceil(target_rate * len(margins)))) - 1
            offset = float(margins[idx])
        self.null_infer_offset.fill_(offset)
        self._warned = True
        return offset, target_rate

    @torch.no_grad()
    def correction_ratio(self, samples, **kw):
        """||summed correction|| / ||anchor prediction||. Growth without metric gain
        means the model is overwriting the anchor rather than correcting it."""
        num = den = 0.0
        for s in samples:
            base = self.anchor_prediction(s)
            pred, _ = self.forward_one(s, **kw)
            num += float((pred - base).norm())
            den += float(base.norm())
        return num / max(den, 1e-12)


def _self_test():
    torch.set_num_threads(2)
    torch.manual_seed(0)
    from section4_fusion import TextCNN
    W, T, TARGET = {"D": 512, "R": 640, "P": 320}, 99, 32

    def make(seed):
        g = torch.Generator().manual_seed(seed)
        sp = tuple((a, a + 3) for a in range(0, 3 * T, 3))
        return align_cds(torch.randn(T, W["D"], generator=g),
                         torch.randn(3 * T, W["R"], generator=g),
                         torch.randn(T, W["P"], generator=g), sp)

    data = [make(s) for s in (1, 2, 3, 4)]
    head = TextCNN(W["R"], outputs=1)                 # stands in for the trained single
    net = Stage0(W, anchor="R", anchor_head=head, out_dim=1)
    kw = dict(target=TARGET, policy="P1")
    K = len(uniform(T, TARGET))
    print(f"K = {K} anchor blocks, J = {2 * K} candidates, out_dim = 1")

    net.eval()
    with torch.no_grad():
        base = torch.stack([net.anchor_prediction(s) for s in data])
        t0, _ = net(data, mode="anchor", **kw)
        assert torch.equal(t0, base), "T0 must be the anchor exactly"
        forced = net.null_infer_offset.clone()
        net.null_infer_offset.fill_(1e9)              # force every block to NULL
        allnull, logs = net(data, mode="selective", **kw)
        assert torch.equal(allnull, base), "all-NULL must equal the anchor bit-exactly"
        assert all(i == 0 for lg in logs for i, _ in lg.values())
        net.null_infer_offset.copy_(forced)
    print("PASS: T0 and all-NULL both reproduce the anchor with zero error")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        uncal = net.null_rate(data, "eval", **kw)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught)
    sampled = net.null_rate(data, "train", **kw)
    off, tgt = net.calibrate_null_offset(data, **kw)
    cal = net.null_rate(data, "eval", **kw)
    print(f"NULL rate  training {sampled:.3f} | inference uncalibrated {uncal:.3f} "
          f"| calibrated {cal:.3f} at offset {off:+.3f} (log J = {math.log(2*K):.3f})")
    assert abs(cal - tgt) <= 1.0 / (len(data) * K) + 1e-9

    frozen = [p.detach().clone() for p in net.anchor_head.parameters()]
    net.train()
    opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=1e-3)
    for mode in ("global", "selective", "dense"):
        opt.zero_grad(set_to_none=True)
        pred, _ = net(data, mode=mode, tau=0.8, **kw)
        assert pred.shape == (len(data), 1) and torch.isfinite(pred).all()
        F.mse_loss(pred, pred.new_zeros(pred.shape)).backward()
        grads = {g: sum(float(p.grad.norm()) for n, p in net.named_parameters()
                        if p.grad is not None and n.startswith(g))
                 for g in ("P.", "WQ.", "WK.", "w0.", "correctors.")}
        print(f"  mode={mode:9s} " + " ".join(f"{k}{v:.2e}" for k, v in grads.items()))
        if mode == "selective":
            assert all(v > 0 for v in grads.values()), grads
        opt.step()
    assert all(p.grad is None for p in net.anchor_head.parameters()), "anchor head got gradients"
    assert all(torch.equal(a, b) for a, b in zip(frozen, net.anchor_head.parameters())), \
        "anchor head changed"
    print("PASS: router and correctors train; anchor head frozen and unchanged")

    net.eval()
    with torch.no_grad():
        sel, _ = net(data, mode="selective", **kw)
        shuf, _ = net(data, mode="selective", aux_shuffle=True, **kw)
        dense, _ = net(data, mode="dense", **kw)
        glob, _ = net(data, mode="global", **kw)
    assert not torch.equal(sel, shuf) and not torch.equal(sel, dense)
    print(f"Arms differ: T3 {float(sel[0]):+.5f} | T4 {float(shuf[0]):+.5f} "
          f"| T5 {float(dense[0]):+.5f} | T2 {float(glob[0]):+.5f} | T0 {float(base[0]):+.5f}")
    print(f"correction / anchor norm ratio = {net.correction_ratio(data, **kw):.2e}")

    head3 = nn.Sequential(TextCNN(W["R"], outputs=3))
    net3 = Stage0(W, anchor="R", anchor_head=head3, out_dim=3)
    net3.calibrate_null_offset(data, **kw)
    net3.eval()
    with torch.no_grad():
        p3, _ = net3([data[0]], mode="selective", **kw)
    assert p3.shape == (1, 3)
    print("PASS: three-class additive-logit form (E. coli) returns [B, 3]")
    print("These checks do not measure predictive accuracy.")


if __name__ == "__main__":
    _self_test()
