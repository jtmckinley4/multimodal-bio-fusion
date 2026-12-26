"""When should a block use information from another encoder?

Mina's selective residual block cross-attention, Sections 1.2 and 2–5.
See stage0_anchored.py and section4_fusion.py in selective_routing_reference.
Both paths start with cached embeddings from frozen encoders. A route picks
a block in another stream or declines the correction (NULL).

Stage 0 (T3) corrects a prediction:
    prediction = frozen_T0 + sum(delta[k] for k in anchor_blocks) / K
K counts all anchor blocks, including those with zero correction. The router
and attention layers learn a correction in output units. For classification
these are logits. All NULL reproduces the saved T0 prediction.

Section 4 (D) corrects features before prediction:
    corrected_block = normalized_block + attention_update
The router, attention layers and prediction head train together. All NULL
leaves the normalized embeddings unchanged. Compare with the same head
with routing disabled to isolate the effect of the updates.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..selective_routing_reference.section4_fusion import CrossAttention, temperature as temperature
from ..textcnn import TextCNN
from .blocks import partition

STAGE0 = ("T0", "T1", "T2", "T3", "T4", "T5")
FEATURE = ("A0", "A1", "A2", "B", "C", "D", "E", "S", "D2", "Dgate")
ROUTED = ("T3", "T4", "D", "D2", "Dgate")


def pad(blocks):
    values = pad_sequence(blocks, batch_first=True)
    sizes = torch.tensor(list(map(len, blocks)), device=values.device)
    return values, torch.arange(values.size(1), device=values.device)[None, :] < sizes[
        :, None
    ]


class Predictor(nn.Module):
    """Join coding features at each codon for TextCNN.

    Molecular partners have independent positions. Pool each stream over
    its own positions (mean and maximum) before joining the two summaries.
    """

    def __init__(self, widths, outputs, coding):
        super().__init__()
        self.keys = tuple(widths)
        self.coding = coding
        width = sum(widths.values())
        self.head = (
            TextCNN(width, outputs)
            if coding
            else nn.Sequential(
                nn.Linear(2 * width, 128), nn.GELU(), nn.Linear(128, outputs)
            )
        )

    def forward(self, rows):
        if self.coding:
            x, mask = pad([torch.cat([row[m] for m in self.keys], -1) for row in rows])
            return self.head(x, mask)
        pooled = [
            torch.cat([v for m in self.keys for v in (row[m].mean(0), row[m].amax(0))])
            for row in rows
        ]
        return self.head(torch.stack(pooled))


class Attention(nn.Module):
    """One ordered pair. For Stage 0, pool the attended values before predicting a delta."""

    def __init__(self, d, other, da, outputs=None):
        super().__init__()
        self.anchored = outputs is not None
        if self.anchored:
            self.q = nn.Linear(d, da, bias=False)
            self.k = nn.Linear(other, da, bias=False)
            self.v = nn.Linear(other, da, bias=False)
            self.out = nn.Linear(da, outputs)
            nn.init.normal_(self.out.weight, std=1e-3)
            nn.init.zeros_(self.out.bias)
        else:
            # Keep checkpoint keys while batching Mina's ordered-pair projections.
            pair = CrossAttention(d, other, da)
            self.q, self.k, self.v, self.out = pair.Wq, pair.Wk, pair.Wv, pair.Wo

    def forward(self, q, partner, mask, valid):
        # Each row is a query/partner block pair. Padding must receive no
        # attention, even when the last partner block has only one token.
        y = F.scaled_dot_product_attention(
            self.q(q), self.k(partner), self.v(partner), attn_mask=valid[:, None, :]
        )
        if self.anchored:
            y = (y * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return self.out(y)


class Fusion(nn.Module):
    """Apply one experimental condition to a batch of unpadded examples.

    T0 fits the anchor predictor. T2–T5 receive its frozen predictions from
    Trial.cache_anchor. T1 instead trains a predictor on concatenated features.
    """

    def __init__(self, widths, outputs, arm, anchor=None, dr=64, da=128, target=32):
        super().__init__()
        self.coding = set(widths) == {"D", "R", "P"}
        self.mods = ("D", "R", "P") if self.coding else ("R", "P")
        if set(widths) != set(self.mods) or arm not in FEATURE + STAGE0:
            raise ValueError("Unknown encoder combination or experiment")
        if not self.coding and arm in STAGE0 + ("C",):
            raise ValueError("This comparison requires aligned coding sequences")
        self.anchor = anchor if arm in STAGE0 and arm != "T1" else None
        if arm in STAGE0 and anchor not in widths:
            raise ValueError("Specify the frozen reference encoder")
        self.arm, self.target, self.widths = arm, target, widths
        self.queries = (self.anchor,) if self.anchor else self.mods
        self.register_buffer("offset", torch.tensor(0.0))
        self.random_rates = {}
        if not self.anchor or arm == "T0":
            keys = self.queries if arm == "T0" else self.mods
            self.predict = Predictor({m: widths[m] for m in keys}, outputs, self.coding)
        pairs = [(m, n) for m in self.queries for n in self.mods if n != m]
        if arm in ROUTED + ("S",):
            self.project = nn.ModuleDict(
                {m: nn.Linear(d, dr, bias=False) for m, d in widths.items()}
            )
            self.query = nn.Linear(2 * dr, dr, bias=False)
            self.key = nn.Linear(2 * dr, dr, bias=False)
            self.null = nn.Linear(2 * dr, 1)
            nn.init.zeros_(self.null.weight)
            nn.init.zeros_(self.null.bias)
        if arm in ROUTED + ("B", "C", "E", "T2", "T5"):
            self.attn = nn.ModuleDict(
                {
                    m + n: Attention(
                        widths[m], widths[n], da, outputs if self.anchor else None
                    )
                    for m, n in pairs
                }
            )
        if arm in ("A2", "S"):
            # Budget the independent MLPs against D, including its router.
            budget = sum(2 * da * (widths[m] + widths[n]) for m, n in pairs)
            budget += dr * sum(widths.values()) + 4 * dr**2 + 2 * dr + 1
            extra = dr if arm == "S" else 0
            if extra:
                self.value = nn.ModuleDict(
                    {m: nn.Linear(2 * dr, dr, bias=False) for m in widths}
                )
                budget -= sum(
                    p.numel()
                    for name, p in self.named_parameters()
                    if not name.startswith("predict.")
                )
            h = max(
                1,
                round(
                    (budget - sum(widths.values()))
                    / sum(2 * d + extra + 1 for d in widths.values())
                ),
            )
            self.mlp = nn.ModuleDict()
            for m, d in widths.items():
                layer = nn.Sequential(
                    nn.Linear(d + extra, h), nn.GELU(), nn.Linear(h, d)
                )
                nn.init.normal_(layer[-1].weight, std=1e-3)
                nn.init.zeros_(layer[-1].bias)
                self.mlp[m] = layer

    def normalize(self, row):
        if set(row) != set(self.mods) or any(
            x.ndim != 2 or not len(x) or x.size(1) != self.widths[m]
            for m, x in row.items()
        ):
            raise ValueError("Expected valid tokens only, at the configured widths")
        if self.coding and self.arm != "T4" and len(set(map(len, row.values()))) != 1:
            raise ValueError("Coding streams must share a codon grid")
        return {
            m: x.detach()
            if self.arm == "A0"
            else F.layer_norm(x.detach(), (x.size(1),))
            for m, x in row.items()
        }

    def _choose(self, partner, null_raw, tau):
        """Return one row per query block, with NULL first, then J partner blocks.

        Training samples a hard route with a differentiable approximation
        for the backward pass. Inference takes the largest adjusted score.
        """
        partner, null_raw = partner.float(), null_raw.float()
        J = partner.size(1)
        if self.arm == "Dgate":
            # Factor interaction propensity out of the conditional partner distribution.
            null_raw = null_raw + partner.logsumexp(1)
        elif self.training:
            # With J equal-scoring partners and the same raw NULL score,
            # adding log(J) gives NULL half the probability, even as J grows.
            null_raw = null_raw + math.log(J)
        logits = torch.cat([null_raw[:, None], partner], 1)
        if self.training:
            if self.arm != "D2":
                return F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
            noisy = logits - torch.empty_like(logits).exponential_().log()
            soft = (noisy / tau).softmax(1)
            hard = F.one_hot(noisy.argmax(1), J + 1).to(soft)
            if self.arm == "D2" and J > 1:
                second = noisy[:, 1:].topk(2).indices[:, 1]
                other = F.one_hot(second + 1, J + 1).to(soft)
                hard = torch.where(hard[:, :1].bool(), hard, (hard + other) / 2)
            return hard + (soft - soft.detach())
        if self.arm != "D2":
            # Reusing log(J) for argmax could reject every correction and
            # make a routing failure look like no benefit from fusion.
            # Match the reference argmax, including NULL and partner ties.
            logits[:, 0] += self.offset
            return F.one_hot(logits.argmax(1), J + 1).to(partner)
        active = (partner.amax(1) - null_raw) > self.offset
        count = min(J, 2 if self.arm == "D2" else 1)
        idx = partner.topk(count).indices
        weights = torch.zeros_like(logits)
        weights[:, 0] = (~active).float()
        weights.scatter_(1, idx + 1, active[:, None].expand_as(idx).float() / count)
        return weights

    def _attention(self, m, partners, padded, weights):
        """Sum weighted corrections by query block. NULL contributes zero.

        Batch block pairs within each ordered pair of modalities. During
        inference only selected pairs need attention. During training a
        zero forward weight can still have a nonzero derivative.
        """
        q, mask = padded[m]
        correction = None
        start = 0
        for n in partners:
            kv, valid = padded[n]
            w = weights[:, start : start + len(kv)]
            start += len(kv)
            if self.training and self.arm in ROUTED:
                # Evaluate every candidate so the straight-through gradient reaches the router.
                i = torch.arange(len(q), device=q.device).repeat_interleave(len(kv))
                j = torch.arange(len(kv), device=q.device).repeat(len(q))
            else:
                i, j = w.nonzero(as_tuple=True)
                if not len(i):
                    continue
            y = self.attn[m + n](q[i], kv[j], mask[i], valid[j])
            scaled = y * w[i, j].reshape(-1, *([1] * (y.ndim - 1)))
            if correction is None:
                correction = scaled.new_zeros((len(q), *y.shape[1:]))
            correction = correction.index_add(0, i, scaled)
        return correction

    def transform(
        self, z, spans, tau, rng, force_null=False, margins=None, null_mass=None,
        logj_null=None, trace=None,
    ):
        """Route one example. Calibration collects scores before any correction.

        Each span indexes positions in its own stream. Only C assumes
        corresponding blocks across streams. A shared block index alone
        does not establish correspondence between two molecules.
        """
        if trace is not None and (self.arm != "T3" or self.training or margins is not None or force_null):
            raise ValueError("Inspect one T3 example during calibrated inference only")
        if force_null or self.arm in ("A0", "A1", "T0", "T1"):
            return z, []
        if self.arm == "A2":
            return {m: x + self.mlp[m](x) for m, x in z.items()}, []
        if self.arm in ("B", "T2"):
            # One block per stream gives whole-sequence cross-attention.
            spans = {m: [(0, len(x))] for m, x in z.items()}
        padded, summary, sizes = {}, {}, {}
        for m, x in z.items():
            parts = [x[a:b] for a, b in spans[m]]
            if (
                not parts
                or spans[m][0][0] != 0
                or spans[m][-1][1] != len(x)
                or any(
                    a >= b or (i and a != spans[m][i - 1][1])
                    for i, (a, b) in enumerate(spans[m])
                )
            ):
                raise ValueError("Incomplete or overlapping partition")
            sizes[m] = list(map(len, parts))
            values, valid = padded[m] = pad(parts)
            if hasattr(self, "project"):
                u = self.project[m](values)
                if trace is not None:
                    trace.setdefault("projected", {})[m] = u.detach()
                # [blocks, 2 * router width]. Padding adds zero to the sum
                # but could win the maximum when every real value is negative.
                summary[m] = torch.cat(
                    [
                        u.sum(1) / valid.sum(1, keepdim=True),
                        u.masked_fill(~valid[..., None], -torch.inf).amax(1),
                    ],
                    1,
                )
        result, stats = {}, []
        for m in self.queries:
            partners = [n for n in self.mods if n != m]
            candidates = [(n, j) for n in partners for j in range(len(sizes[n]))]
            K, J = len(sizes[m]), len(candidates)
            x, mask = padded[m]
            weights = x.new_zeros(K, J)
            if self.arm in ("B", "T2", "T5"):
                # T5 keeps the blocks but averages over every partner
                # instead of learning which block to consult.
                weights.fill_(1 / J)
            elif self.arm == "C":
                if any(spans[n] != spans[m] for n in partners):
                    raise ValueError("C requires corresponding boundaries")
                weights = torch.eye(K, device=x.device).repeat(1, len(partners)) / len(
                    partners
                )
            elif self.arm == "E":
                # Preserve D's training frequencies while removing any
                # dependence of the random choice on this example's content.
                rates = self.random_rates[m]
                keys = ["NULL", *partners]
                for i, n in enumerate(
                    rng.choices(keys, [rates.get(a, 0) for a in keys], k=K)
                ):
                    if n != "NULL":
                        weights[
                            i, candidates.index((n, rng.randrange(len(sizes[n]))))
                        ] = 1
            else:
                # Each row scores one query block against all J candidates.
                query = self.query(summary[m])
                keys = self.key(torch.cat([summary[n] for n in partners]))
                partner = query @ keys.T / math.sqrt(query.size(1))
                null_raw = self.null(summary[m]).flatten()
                if self.arm == "S":
                    # S exchanges summaries only. Can they replace attention
                    # over the individual tokens in the partner blocks?
                    context = partner.softmax(1) @ torch.cat(
                        [self.value[n](summary[n]) for n in partners]
                    )
                    fused = torch.cat(
                        [x, context[:, None].expand(-1, x.size(1), -1)], 2
                    )
                    correction = null_raw.sigmoid()[:, None, None] * self.mlp[m](fused)
                elif margins is not None:
                    adjust = partner.logsumexp(1) if self.arm == "Dgate" else 0
                    margins.append((partner.amax(1) - (null_raw + adjust)).detach())
                    if null_mass is not None:
                        null_adjustment = adjust if self.arm == "Dgate" else math.log(J)
                        logits = torch.cat([(null_raw + null_adjustment)[:, None], partner], 1)
                        null_mass.append(logits.softmax(1)[:, 0].detach())
                    continue
                else:
                    if logj_null is not None:
                        # Count hypothetical NULL wins on the same blocks, including ties.
                        # Only the calibrated choice below drives the correction.
                        logj_null.append((null_raw + math.log(J) >= partner.amax(1)).detach())
                    # Drop the NULL column. A T3 row then sums to its binary gate g_k.
                    weights = self._choose(partner, null_raw, tau)[:, 1:]
                    if trace is not None:
                        # Keep the actual forward values for one validation example.
                        trace.update(summaries=summary, queries=query, keys=keys,
                                     candidates=candidates, scores=partner, null=null_raw,
                                     offset=float(self.offset))
            if self.arm != "S":
                correction = self._attention(m, partners, padded, weights)
            if self.anchor:
                # Average over all K queries. Averaging only accepted routes
                # would amplify the remaining corrections as more queries decline.
                result[m] = None if correction is None else correction.mean(0)
                if trace is not None:
                    trace["corrections"] = correction
            else:
                result[m] = z[m] if correction is None else z[m] + correction[mask]
            if self.arm != "S":
                routes = weights.detach().ne(0).cpu().tolist()
                for i, active in enumerate(routes):
                    selected = [pair for pair, on in zip(candidates, active) if on]
                    budget = sum(sizes[n][b] for n, b in selected) * sizes[m][i]
                    cost = sizes[m][i] * sum(len(z[n]) for n in partners)
                    norm = (
                        x.new_zeros(())
                        if correction is None
                        else correction[i, : sizes[m][i]].detach().norm()
                        if not self.anchor
                        else correction[i].detach().norm()
                    )
                    stats.append(
                        (
                            m,
                            J,
                            sizes[m][i],
                            selected,
                            budget,
                            norm,
                            cost if self.arm in ROUTED else budget,
                        )
                    )
        if stats:
            norms = torch.stack(
                [torch.as_tensor(s[5], device=x.device) for s in stats]
            ).tolist()
            stats = [(*s[:5], v, s[-1]) for s, v in zip(stats, norms)]
        return result, stats

    def forward(
        self, rows, *, bases=None, partitions=None, tau=1.0, rng=None, force_null=False,
        logj_null=None, trace=None, query_norms=None,
    ):
        if trace is not None and (len(rows) != 1 or torch.is_grad_enabled()):
            raise ValueError("Inspect a single row with gradients disabled")
        values, diagnostics = [], []
        for i, row in enumerate(rows):
            z = self.normalize(row)
            spans = (
                partitions[i]
                if partitions is not None
                else {m: partition(len(x), self.target) for m, x in z.items()}
            )
            out, info = self.transform(z, spans, tau, rng, force_null,
                                       logj_null=logj_null, trace=trace)
            if query_norms is not None:
                # Same stream and block order as stats. z still holds the normalized
                # input because transform adds corrections out of place.
                query_norms.append(torch.stack([
                    z[m][a:b].detach().norm() for m in self.queries for a, b in spans[m]
                ]).tolist())
            if self.anchor and self.arm != "T0":
                if bases is None:
                    raise ValueError("Frozen predictions required")
                delta = None if force_null else out[self.anchor]
                values.append(bases[i] if delta is None else bases[i] + delta)
            else:
                values.append(out)
            diagnostics.append(info)
        if self.anchor and self.arm != "T0":
            return torch.stack(values), diagnostics
        return self.predict(values), diagnostics
