"""Section 4 of Selective Residual Block Cross-Attention v6, Arm D.

Tested on CPU with Python 3.12 and PyTorch 2.16. Install PyTorch 2.x. The offline self-test
needs only PyTorch. For frozen model extraction also install:
  python -m pip install transformers==4.48.3 rna-fm==0.2.2 safetensors biopython

  python section4_fusion.py                           # synthetic tensors
  python section4_fusion.py --pretrained              # pinned HF snapshots
  python section4_fusion.py --local-root /path/to/models  # nt/, rna/, esm/

The pretrained test uses a toy matched input and an arbitrary scalar loss.
It checks the software, not accuracy. No checkpoints are bundled. The NT
implementation uses two hash-checked custom Python files from InstaDeepAI.

ROUTING CALIBRATION - READ BEFORE RUNNING A BENCHMARK
-----------------------------------------------------
Training samples a route with Gumbel noise; inference takes an argmax. The
multiplicity correction +log J is derived for *sampling*: at equal raw logits
it makes P(NULL) = 1/2 under Gumbel-max. Applied unchanged to an argmax it
means a partner must beat NULL by log J nats of raw score, which at J = 22 is
3.09 nats against a measured partner-score spread near 0.23. Inference then
selects NULL for every block, held-out predictions become bit-identical to the
A1 baseline, and the arm reports "no effect" for a reason that has nothing to
do with biology.

So the inference offset is a separate, calibrated scalar, not log J:

    net.calibrate_null_offset(validation_samples, target=32, policy="P1")

With no target_rate it matches the exact expected training-time NULL rate, so
the routing distribution at inference matches the one the head was trained
under. Until it is called, inference falls back to +log J and warns once.
Always log null_rate() for both modes; an eval rate of 1.000 means the arm is
A1 in disguise and any comparison against A1 is uninformative.

Example with pre-validated coding strings (no UTRs, introns or stop codon):
    enc = FrozenEncoders().to(device)
    sample = enc(dna, rna, protein)  # cache this once per record
    net = Section4(sample.widths).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    net.train()
    opt.zero_grad(set_to_none=True)
    pred, logs = net([sample], target=32, policy="P1", tau=temperature(0, 100))
    loss = F.mse_loss(pred, labels.reshape_as(pred).to(pred))  # example only
    loss.backward()
    opt.step()
    # after training, before scoring the held-out split:
    net.calibrate_null_offset(val_samples, target=32, policy="P1")

For the separate RNA-protein pair task use sample = enc.pair(rna, protein)
and net = Section4(sample.widths).to(device). Use P1 and binary cross
entropy with logits for binary labels. D is excluded for that task only.

For cached features use align_cds(D, R, P, dna_spans), with NO special or
padding rows. Spans are absolute zero-based half-open nucleotide intervals
relative to the start of this CDS. Supply one sample at a time for alignment.
For pre-aligned features use Sample({"D": D, "R": R, "P": P}) with P1 only.
"""

import argparse
import hashlib
import json
import math
import operator
import warnings
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

MODS = ("D", "R", "P")

# The DNA pin below is Nucleotide Transformer v2 50M (hidden width 512).
# The written protocol's worked example and verification table use HyenaDNA
# d256 instead, and the progress report used NT-v2 100M. These must be
# reconciled before any benchmark run: change SNAPSHOTS["nt"] and
# REFERENCE_WIDTHS together, or the self-test will flag the mismatch.
SNAPSHOTS = {
    "nt": ("InstaDeepAI/nucleotide-transformer-v2-50m-multi-species",
           "81b29e5786726d891dbf929404ef20adca5b36f1"),
    "rna": ("Taykhoom/RNA-FM", "204c14d9e7ac506e5070f34d7af6832c72c5fc5d"),
    "esm": ("facebook/esm2_t6_8M_UR50D", "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"),
}
REFERENCE_WIDTHS = {"D": 512, "R": 640, "P": 320}
NT_CODE = {
    "esm_config.py": "a44e859baa08465ecdcd76b0a73f6e4fe011245a212931c403de1149ae9613ec",
    "modeling_esm.py": "f2b003f45d2fa4f94e92d8bbef927b719dfdd7ab7c7a95743daa2b10ab140cb3",
}


def _as_index(value, what="boundary"):
    """Accept any integer type (numpy, torch) but never bool."""
    if isinstance(value, bool):
        raise ValueError(f"Expected an integer {what}, not a bool")
    try:
        return operator.index(value)
    except TypeError:
        raise ValueError(f"Expected an integer {what}, got {type(value).__name__}") from None


def temperature(step, total_steps):
    """Linear 1 to 0.5 over the first half of training, then fixed."""
    if total_steps <= 0 or step < 0:
        raise ValueError("Invalid step count")
    return 1.0 - 0.5 * min(1.0, 2.0 * step / total_steps)


def uniform(T, target):
    """P1 on the common codon grid. Final block may be shorter."""
    T, target = _as_index(T, "length"), _as_index(target, "target")
    if T <= 0 or target <= 0:
        raise ValueError("Lengths must be positive")
    return [(s, min(s + target, T)) for s in range(0, T, target)]


def partition_constrained(T, target, forbidden=(), required=()):
    """Nearest legal internal cut, breaking ties toward the earlier cut."""
    T, target = _as_index(T, "length"), _as_index(target, "target")
    if T <= 0 or target <= 0:
        raise ValueError("Lengths must be positive")
    banned = {_as_index(i) for i in forbidden}
    fixed = {_as_index(i) for i in required}
    if banned & fixed or any(not 0 < i < T for i in banned | fixed):
        raise ValueError("Conflicting or invalid internal boundaries")
    bounds = [0]
    for end in sorted(fixed | {T}):
        while end - bounds[-1] > target:
            start = bounds[-1]
            legal = (c for c in range(start + 1, end) if c not in banned)
            cut = min(legal, key=lambda c: (abs(c-start-target), c), default=None)
            if cut is None:
                break  # retain an indivisible span even when longer than target
            bounds.append(cut)
        if bounds[-1] != end:
            bounds.append(end)
    return list(zip(bounds, bounds[1:]))


def check_spans(spans, length):
    """Require an exact, ordered, nonoverlapping cover without padding."""
    length = _as_index(length, "length")
    cursor = 0
    for left, right in spans:
        left, right = _as_index(left), _as_index(right)
        if left != cursor or right <= left:
            raise ValueError("Expected nonempty contiguous integer token spans")
        cursor = right
    if cursor != length or length <= 0:
        raise ValueError("Token spans do not cover the entire coding sequence")


def legal_codon_cuts(spans, cds_start, cds_end):
    """Return codon offsets whose nucleotide edge is a true token edge.

    cds_start is the first base of the first complete codon. This helper
    also supports an offset CDS in a larger coordinate system. The main
    extractor below accepts CDS-only inputs. A partial edge is rejected.
    """
    cds_start, cds_end = _as_index(cds_start), _as_index(cds_end)
    if cds_start < 0 or cds_end <= cds_start or (cds_end - cds_start) % 3:
        raise ValueError("Need a known complete reading frame")
    if not spans:
        raise ValueError("No token spans")
    check_spans(spans, spans[-1][1])
    edges = {0, *(_as_index(end) for _, end in spans)}
    if not {cds_start, cds_end} <= edges:
        raise ValueError("CDS boundary bisects a token or is outside the input")
    return {(b - cds_start) // 3 for b in edges
            if cds_start < b < cds_end and (b - cds_start) % 3 == 0}


@dataclass
class Sample:
    x: dict[str, torch.Tensor]
    dna_spans: tuple[tuple[int, int], ...] | None = None

    @property
    def widths(self):
        return {m: v.shape[1] for m, v in self.x.items()}

    def blocks(self, target, policy):
        T = len(self.x["P"])
        if policy == "P1":
            return uniform(T, target)
        if policy != "P2" or self.dna_spans is None:
            raise ValueError("Use P1 or supply DNA nucleotide spans for P2")
        check_spans(self.dna_spans, 3*T)
        # All RNA nucleotide boundaries and protein residue edges are available.
        # Also respect the original DNA token edges, even after pooling.
        legal = legal_codon_cuts(self.dna_spans, 0, 3*T)
        return partition_constrained(T, target, forbidden=set(range(1, T)) - legal)


def align_cds(D, R, P, dna_spans):
    """Map cached native embeddings to [T, d_m] by nucleotide overlap.

    D: one row per NT token, R: one per base, P: one per residue.
    A six-mer spanning two full codons contributes the same vector to both.
    No sub-token information is recovered. Assumes validated biological pairing.
    """
    if any(x.ndim != 2 or not x.is_floating_point() for x in (D, R, P)):
        raise ValueError("Expected three floating point matrices")
    T = P.size(0)
    spans = tuple((_as_index(a), _as_index(b)) for a, b in dna_spans)
    if len(D) != len(spans) or len(R) != 3*T:
        raise ValueError("Mismatch between embeddings, token spans and protein length")
    check_spans(spans, 3*T)
    widths = torch.tensor([b-a for a, b in spans], device=D.device)
    dna_per_base = D.detach().repeat_interleave(widths, dim=0, output_size=3*T)
    x = {"D": dna_per_base.reshape(T, 3, -1).mean(1),
         "R": R.detach().reshape(T, 3, -1).mean(1), "P": P.detach()}
    return Sample(x, spans)


def _snapshot(name, root):
    if root is not None:
        return Path(root) / name
    from huggingface_hub import snapshot_download
    repo, revision = SNAPSHOTS[name]
    files = (["vocab.json"] if name == "rna" else
             ["config.json", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"])
    if name == "nt":
        files.extend(NT_CODE)
    return Path(snapshot_download(repo, revision=revision,
                                  allow_patterns=files + ["model.safetensors"]))


def _rna_model(folder):
    """Use the original RNA-FM architecture with converted backbone weights."""
    import fm
    from safetensors.torch import load_file
    alphabet = fm.Alphabet.from_architecture("roberta_large", "rna")
    if alphabet.tok_to_idx != json.loads((folder / "vocab.json").read_text()):
        raise ValueError("RNA-FM vocabulary mismatch")
    args = argparse.Namespace(arch="roberta_large", layers=12, embed_dim=640,
                              ffn_embed_dim=5120, attention_heads=20, max_positions=1024,
                              emb_layer_norm_before=True, token_dropout=False)
    model = fm.BioBertModel(args, alphabet)
    state = load_file(str(folder / "model.safetensors"))
    backbone = {k.removeprefix("rnafm."): v for k, v in state.items() if k.startswith("rnafm.")}
    info = model.load_state_dict(backbone, strict=False)
    # Contact and masked-language prediction heads are unused for layer 12.
    if info.unexpected_keys or any(not k.startswith(("contact_head.", "lm_head."))
                                   for k in info.missing_keys):
        raise RuntimeError(f"Incomplete RNA-FM backbone: {info}")
    return model, alphabet


class FrozenEncoders(nn.Module):
    """Three frozen encoders, always in evaluation mode, separate from Section4."""

    def __init__(self, local_root=None):
        super().__init__()
        from transformers import AutoModelForMaskedLM, EsmTokenizer
        self.tokenizers = {}
        self.models = nn.ModuleDict()
        for m, name in (("D", "nt"), ("P", "esm")):
            folder = _snapshot(name, local_root)
            if name == "nt":
                for file, digest in NT_CODE.items():
                    if hashlib.sha256((folder / file).read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Unexpected NT-v2 source: {file}")
            self.tokenizers[m] = EsmTokenizer.from_pretrained(str(folder), local_files_only=True)
            model, info = AutoModelForMaskedLM.from_pretrained(
                str(folder), trust_remote_code=(name == "nt"), local_files_only=True,
                use_safetensors=True, output_loading_info=True)
            if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError(f"Checkpoint mismatch for {name}: {info}")
            self.models[m] = model
        rna, self.alphabet = _rna_model(_snapshot("rna", local_root))
        self.models["R"] = rna
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)  # also protects against parent.train()

    def _features(self, m, sequence):
        tok, model = self.tokenizers[m], self.models[m]
        data = tok(sequence, return_tensors="pt", truncation=False, padding=False)
        ids = data.input_ids[0].tolist()
        if len(ids) > (1000 if m == "D" else 1024):
            raise ValueError("Outside the conservative context limit. Never truncate paired streams.")
        keep = [i for i, t in enumerate(ids) if t not in tok.all_special_ids]
        pieces = tok.convert_ids_to_tokens([ids[i] for i in keep])
        if "".join(pieces) != sequence or (m == "P" and len(pieces) != len(sequence)):
            raise ValueError("Cannot map tokenizer output exactly to input coordinates")
        spans, cursor = [], 0
        for piece in pieces:
            spans.append((cursor, cursor + len(piece)))
            cursor += len(piece)
        out = model(**data.to(next(model.parameters()).device), output_hidden_states=True)
        return out.hidden_states[-1][0, keep].float(), spans

    @torch.no_grad()
    def forward(self, dna, rna, protein):
        """Matched spliced CDS only, standard genetic code, no terminal stop."""
        from Bio.Seq import Seq
        dna, rna, protein = [s.strip().upper() for s in (dna, rna, protein)]
        if not protein or len(dna) != 3*len(protein) or len(rna) > 1022:
            raise ValueError("Need a nonempty matched CDS within the RNA-FM context")
        if set(dna) - set("ACGT") or dna.replace("T", "U") != rna:
            raise ValueError("Expected matching unambiguous coding-strand DNA and RNA")
        if "*" in protein or str(Seq(dna).translate()) != protein:
            raise ValueError("Protein does not match a stop-free, standard-code CDS")
        D, spans = self._features("D", dna)
        P, _ = self._features("P", protein)
        return align_cds(D, self._rna_features(rna, D.device), P, spans)

    def _rna_features(self, rna, device):
        tokens = self.alphabet.get_batch_converter()([("sample", rna)])[2].to(device)
        start = int(self.alphabet.prepend_bos)
        if tokens.size(1) != start + len(rna) + int(self.alphabet.append_eos):
            raise ValueError("Expected one RNA-FM token per nucleotide")
        R = self.models["R"](tokens, repr_layers=[12])["representations"][12]
        return R[0, start:start+len(rna)].float()

    @torch.no_grad()
    def pair(self, rna, protein):
        """Independent molecules, native coordinates, no DNA branch."""
        rna, protein = rna.strip().upper(), protein.strip().upper()
        if not 0 < len(rna) <= 1022 or set(rna) - set("ACGUN") or not protein:
            raise ValueError("Expected nonempty RNA and protein within the supported limits")
        P, _ = self._features("P", protein)
        return Sample({"R": self._rna_features(rna, P.device), "P": P})


class CrossAttention(nn.Module):
    """One ordered pair, with query width restored by Wo."""
    def __init__(self, dm, dn, da):
        super().__init__()
        self.Wq = nn.Linear(dm, da, bias=False)
        self.Wk = nn.Linear(dn, da, bias=False)
        self.Wv = nn.Linear(dn, da, bias=False)
        self.Wo = nn.Linear(da, dm, bias=False)
        nn.init.normal_(self.Wo.weight, std=1e-3)

    def forward(self, block, partner):
        Q, K, V = self.Wq(block), self.Wk(partner), self.Wv(partner)
        probs = (Q @ K.T / math.sqrt(Q.size(-1))).softmax(dim=-1)
        return self.Wo(probs @ V)


class TextCNN(nn.Module):
    """Small example head. Replace with the study's identical head for all arms."""
    def __init__(self, width, outputs=1):
        super().__init__()
        self.convs = nn.ModuleList(nn.Conv1d(width, 32, k, padding=k//2) for k in (3, 5))
        self.out = nn.Linear(64, outputs)

    def forward(self, H):
        x = H.T.unsqueeze(0)  # one unpadded [1, channels, T] example
        return self.out(torch.cat([F.relu(c(x)).amax(-1) for c in self.convs], -1))[0]


class Section4(nn.Module):
    """Arm D. Coding head takes [T, sum(d_m)], pair head takes [2*sum(d_m)]."""

    def __init__(self, widths, dr=64, da=128, head=None):
        super().__init__()
        self.coding = set(widths) == set(MODS)
        self.mods = MODS if self.coding else ("R", "P")
        if set(widths) != set(self.mods) or min(dr, da, *widths.values()) <= 0:
            raise ValueError("Expected positive widths for D/R/P or R/P and positive dr, da")
        self.widths = dict(widths)
        self.LN = nn.ModuleDict({m: nn.LayerNorm(widths[m], eps=1e-5,
                                                elementwise_affine=False) for m in self.mods})
        self.P = nn.ModuleDict({m: nn.Linear(widths[m], dr, bias=False) for m in self.mods})
        self.WQ = nn.Linear(2*dr, dr, bias=False)
        self.WK = nn.Linear(2*dr, dr, bias=False)
        self.w0 = nn.Linear(2*dr, 1)
        nn.init.zeros_(self.w0.bias)
        nn.init.zeros_(self.w0.weight)
        # Inference-time NULL offset. NaN means "not calibrated": inference then
        # falls back to +log J and warns, because log J is a sampling quantity
        # and over-selects NULL under an argmax. Set by calibrate_null_offset.
        self.register_buffer("null_infer_offset", torch.tensor(float("nan")))
        self._warned = False
        # Every pair is registered before constructing the optimizer.
        self.pairs = nn.ModuleDict({
            f"{m}__{n}": CrossAttention(widths[m], widths[n], da)
            for m in self.mods for n in self.mods if m != n
        })
        if head is None:
            width = sum(widths.values())
            head = (TextCNN(width) if self.coding else
                    nn.Sequential(nn.Linear(2*width, 128), nn.GELU(), nn.Linear(128, 1)))
        self.head = head

    # ---- shared pieces -------------------------------------------------
    def normalize(self, sample):
        x = sample.x
        if set(x) != set(self.mods) or any(x[m].ndim != 2 or not len(x[m]) or x[m].size(1) != self.widths[m]
                                      for m in self.mods):
            raise ValueError("Expected one [T, d_m] matrix for each configured modality")
        if self.coding and not (len(x["D"]) == len(x["R"]) == len(x["P"]) > 0):
            raise ValueError("Coding readout requires aligned, nonempty, equal-length streams")
        return {m: self.LN[m](x[m].detach().to(self.WQ.weight)) for m in self.mods}

    def _spans(self, sample, Z, target, policy):
        if self.coding:
            shared = sample.blocks(target, policy)
            spans = {m: shared for m in self.mods}
        else:
            if policy != "P1":
                raise ValueError("Independent pairs have no shared coding frame. Use P1.")
            spans = {m: uniform(len(Z[m]), target) for m in self.mods}
        for m in self.mods:
            check_spans(spans[m], len(Z[m]))
        return spans

    def _summaries(self, blocks):
        out = {}
        for m in self.mods:
            out[m] = []
            for block in blocks[m]:
                u = self.P[m](block)
                out[m].append(torch.cat([u.mean(0), u.amax(0)]))
        return out

    def _candidates(self, m, blocks):
        return [(n, j) for n in self.mods if n != m for j in range(len(blocks[n]))]

    def _raw_scores(self, m, k, summaries, cands):
        """Raw NULL score r_0 and the J partner scores, before any offset."""
        s = summaries[m][k]
        query = self.WQ(s)
        keys = self.WK(torch.stack([summaries[n][j] for n, j in cands]))
        return self.w0(s).reshape(()), keys @ query / math.sqrt(query.numel())

    def readout(self, Y):
        if not self.coding:
            pooled = [v for m in self.mods for v in (Y[m].mean(0), Y[m].amax(0))]
            return self.head(torch.cat(pooled))
        return self.head(torch.cat([Y[m] for m in self.mods], dim=-1))

    def baseline(self, sample):
        """A1 with the *same* predictor weights, for the exact NULL check."""
        return self.readout(self.normalize(sample))

    # ---- routing -------------------------------------------------------
    def _infer_offset(self, J):
        """Offset added to r_0 at inference. Calibrated, or log J with a warning."""
        c = float(self.null_infer_offset)
        if math.isnan(c):
            if not self._warned:
                warnings.warn(
                    "Routing is uncalibrated: inference is falling back to +log J, "
                    "which is a sampling correction and typically selects NULL for "
                    "every block under an argmax. Call calibrate_null_offset() on "
                    "validation data before reporting held-out numbers.",
                    RuntimeWarning, stacklevel=3)
                self._warned = True
            return math.log(J)
        return c

    def route(self, m, k, blocks, summaries, tau, force_null):
        b = blocks[m][k]
        cands = self._candidates(m, blocks)
        J = len(cands)
        if force_null or J == 0:
            return b, 0, None
        null_raw, partner_scores = self._raw_scores(m, k, summaries, cands)

        def correction(n, j):
            return self.pairs[f"{m}__{n}"](b, blocks[n][j])

        if self.training:
            # +log J is the sampling correction: equal raw scores give P(NULL)=1/2.
            logits = torch.cat([(null_raw + math.log(J))[None], partner_scores])
            # a has hard forward values and a soft surrogate derivative.
            a = F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1)
            C = torch.stack([torch.zeros_like(b)] + [correction(n, j) for n, j in cands])
            y = b + (a[:, None, None] * C).sum(0)
            idx = int(a.detach().argmax())  # diagnostics only
        else:
            # Argmax needs its own offset; see _infer_offset and the module docstring.
            logits = torch.cat([(null_raw + self._infer_offset(J))[None], partner_scores])
            idx = int(logits.argmax())  # ties favour NULL, which is index 0
            y = b if idx == 0 else b + correction(*cands[idx-1])
        return y, idx, None if idx == 0 else cands[idx-1]

    # ---- diagnostics and calibration -----------------------------------
    @torch.no_grad()
    def block_scores(self, sample, target=32, policy="P1"):
        """Per query block, the raw NULL score and the raw partner scores.

        Corrections are never evaluated, so this is cheap enough to run over a
        whole validation split.
        """
        was = self.training
        self.eval()
        try:
            Z = self.normalize(sample)
            spans = self._spans(sample, Z, target, policy)
            blocks = {m: [Z[m][s:e] for s, e in spans[m]] for m in self.mods}
            summaries = self._summaries(blocks)
            out = []
            for m in self.mods:
                cands = self._candidates(m, blocks)
                if not cands:
                    continue
                for k in range(len(blocks[m])):
                    out.append(self._raw_scores(m, k, summaries, cands))
        finally:
            self.train(was)
        return out

    @torch.no_grad()
    def null_rate(self, samples, mode="eval", **kw):
        """Fraction of query blocks that take NULL.

        mode="eval"  argmax with the current inference offset.
        mode="train" exact expected rate under Gumbel-max sampling with +log J.
                     Gumbel-max is categorical sampling, so this is the softmax
                     mass on NULL and needs no Monte Carlo.
        """
        if mode not in ("eval", "train"):
            raise ValueError("mode must be 'eval' or 'train'")
        total = count = 0.0
        for s in samples:
            for null_raw, partner in self.block_scores(s, **kw):
                J = partner.numel()
                if mode == "eval":
                    count += float(null_raw + self._infer_offset(J) >= partner.max())
                else:
                    logits = torch.cat([(null_raw + math.log(J))[None], partner])
                    count += float(logits.softmax(0)[0])
                total += 1
        if not total:
            raise ValueError("No routable query blocks in the supplied samples")
        return count / total

    @torch.no_grad()
    def calibrate_null_offset(self, samples, target_rate=None, **kw):
        """Choose the inference offset so argmax routing matches training.

        With target_rate=None the target is the exact expected training-time
        NULL rate on the same samples, so the head meets the same routing
        distribution it was trained under. Returns (offset, target_rate).
        Calibrate on validation data, never on the test split.
        """
        recs = [r for s in samples for r in self.block_scores(s, **kw)]
        if not recs:
            raise ValueError("No routable query blocks in the supplied samples")
        if target_rate is None:
            target_rate = 0.0
            for null_raw, partner in recs:
                logits = torch.cat([(null_raw + math.log(partner.numel()))[None], partner])
                target_rate += float(logits.softmax(0)[0])
            target_rate /= len(recs)
        if not 0.0 <= target_rate <= 1.0:
            raise ValueError("target_rate must lie in [0, 1]")
        # NULL wins at offset c exactly when c >= max(partner) - r_0, so the
        # offset is a quantile of those margins. Exact, no search.
        margins = torch.tensor([float(p.max() - r0) for r0, p in recs]).sort().values
        if target_rate <= 0.0:
            offset = float(margins[0]) - 1.0
        else:
            idx = min(len(margins), max(1, math.ceil(target_rate * len(margins)))) - 1
            offset = float(margins[idx])
        self.null_infer_offset.fill_(offset)
        self._warned = True
        return offset, target_rate

    # ---- forward -------------------------------------------------------
    def forward_one(self, sample, target=32, policy="P1", tau=1.0, force_null=False):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError("Temperature must be positive and finite")
        Z = self.normalize(sample)
        spans = self._spans(sample, Z, target, policy)
        blocks = {m: [Z[m][s:e] for s, e in spans[m]] for m in self.mods}
        summaries = self._summaries(blocks)
        Y, routes = {}, {}
        for m in self.mods:
            updated = []
            for k in range(len(blocks[m])):
                y, idx, partner = self.route(m, k, blocks, summaries, tau, force_null)
                updated.append(y)
                routes[m, k] = (idx, partner)  # (0, None) or (1-based option, (n, j))
            Y[m] = torch.cat(updated, dim=0)
            if Y[m].shape != Z[m].shape:
                raise RuntimeError("Block reassembly changed the input shape")
        return self.readout(Y), routes

    def forward(self, samples, **kwargs):
        """List of unpadded examples, including different valid lengths."""
        results = [self.forward_one(s, **kwargs) for s in samples]
        if not results:
            raise ValueError("Empty batch")
        pred, logs = zip(*results)
        return torch.stack(pred), list(logs)


def _check_partitions():
    for T in range(1, 67):
        for target in range(1, 35):
            spans = uniform(T, target)
            check_spans(spans, T)
            assert spans == partition_constrained(T, target)
    assert uniform(97, 32) == [(0, 32), (32, 64), (64, 96), (96, 97)]
    assert legal_codon_cuts([(0, 6), (6, 12), (12, 18)], 0, 18) == {2, 4}
    assert legal_codon_cuts([(0, 1), (1, 7), (7, 8), (8, 9), (9, 10)], 1, 10) == {2}
    assert partition_constrained(8, 3, required={4}, forbidden={3}) == [(0, 2), (2, 4), (4, 7), (7, 8)]
    assert partition_constrained(6, 2, forbidden=range(1, 6)) == [(0, 6)]
    assert temperature(0, 10) == 1 and temperature(7, 10) == 0.5
    # Unequal overlaps, one token straddling a codon edge.
    a = align_cds(torch.tensor([[2.], [5.]]), torch.ones(6, 1),
                  torch.ones(2, 1), [(0, 4), (4, 6)])
    torch.testing.assert_close(a.x["D"].flatten(), torch.tensor([2., 4.]))
    for bad, why in (((5, 2, {3}, {3}), "conflict"),
                     ((5, 2, {0}, ()), "boundary at 0"),
                     ((5, 2, {True}, ()), "bool boundary")):
        try:
            partition_constrained(*bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted an invalid input: {why}")
    # Any integer type is accepted; bool never is.
    class Idx:
        def __init__(self, v): self.v = v
        def __index__(self): return self.v
    check_spans([(Idx(0), Idx(3)), (Idx(3), Idx(6))], Idx(6))
    try:
        check_spans([(0, True)], 1)
    except ValueError:
        pass
    else:
        raise AssertionError("Accepted a bool span boundary")


def _check_routing_calibration(widths, seed=5):
    """The failure this guards against: argmax NULL collapse at inference."""
    torch.manual_seed(seed)
    T, target = 99, 32
    spans = tuple((a, a+3) for a in range(0, 3*T, 3))
    data = [align_cds(torch.randn(T, widths["D"]), torch.randn(3*T, widths["R"]),
                      torch.randn(T, widths["P"]), spans) for _ in range(4)]
    net = Section4(widths)
    J = 2 * len(uniform(T, target))
    kw = dict(target=target, policy="P1")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        uncal = net.null_rate(data, "eval", **kw)
        assert any(issubclass(w.category, RuntimeWarning) for w in caught), \
            "Uncalibrated inference must warn"
    sampled = net.null_rate(data, "train", **kw)
    offset, target_rate = net.calibrate_null_offset(data, **kw)
    cal = net.null_rate(data, "eval", **kw)
    print(f"  J = {J}, log J = {math.log(J):.3f}")
    print(f"  NULL rate, training (exact, +log J)      : {sampled:.3f}")
    print(f"  NULL rate, inference uncalibrated        : {uncal:.3f}")
    print(f"  calibrated offset {offset:+.3f} -> inference: {cal:.3f}  (target {target_rate:.3f})")
    assert abs(target_rate - sampled) < 1e-6
    assert abs(cal - target_rate) <= 1.0 / (4 * 3 * len(uniform(T, target))) + 1e-9, (cal, target_rate)
    assert not math.isnan(float(net.null_infer_offset))
    # Round-trips through a checkpoint, so held-out scoring stays reproducible.
    clone = Section4(widths)
    clone.load_state_dict(net.state_dict())
    assert float(clone.null_infer_offset) == float(net.null_infer_offset)
    assert abs(clone.null_rate(data, "eval", **kw) - cal) < 1e-9
    return uncal, cal


def self_test(pretrained=False, local_root=None):
    """Use CPU for reproducible checks. No benchmark data or trained head."""
    torch.set_num_threads(2)
    torch.manual_seed(11)
    _check_partitions()
    enc = None
    if pretrained or local_root is not None:
        enc = FrozenEncoders(local_root)
        enc.train()
        assert all(not m.training for m in enc.modules())
        assert all(not p.requires_grad for p in enc.parameters())
        samples = []
        for length in (13, 18):
            # Short artificial, repetitive inputs for interface testing only.
            dna = "ATG" + "GCT" * (length-1)
            samples.append(enc(dna, dna.replace("T", "U"), "M" + "A"*(length-1)))
        widths = samples[0].widths
        print("Pretrained checkpoints loaded. Native DNA token spans:", samples[0].dna_spans)
        if widths != REFERENCE_WIDTHS:
            print(f"NOTE: loaded widths {widths} differ from REFERENCE_WIDTHS "
                  f"{REFERENCE_WIDTHS}. Reconcile SNAPSHOTS with the written protocol.")
    else:
        widths = dict(REFERENCE_WIDTHS)
        samples = []
        for length in (13, 18):
            spans = [(i, i+6) for i in range(0, 6*(length//2), 6)]
            spans.extend((i, i+1) for i in range(6*(length//2), 3*length))
            samples.append(align_cds(torch.randn(len(spans), widths["D"]),
                                     torch.randn(3*length, widths["R"]),
                                     torch.randn(length, widths["P"]), spans))
        print("Synthetic embeddings only")
    sample = samples[0]
    assert sample.widths == widths
    assert sample.blocks(3, "P1") != sample.blocks(3, "P2")
    print("Aligned shapes:", {m: tuple(x.shape) for m, x in sample.x.items()})
    print("P1 / P2:", sample.blocks(3, "P1"), sample.blocks(3, "P2"))
    for s in samples:
        assert all(not v.requires_grad and torch.isfinite(v).all() for v in s.x.values())
        assert s.blocks(32, "P1") == s.blocks(32, "P2")
    torch.manual_seed(123)
    net = Section4(widths)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=0.0)
    ids = {id(p) for group in opt.param_groups for p in group["params"]}
    assert len(net.pairs) == 6 and len(list(net.pairs.parameters())) == 24
    assert all(id(p) in ids for p in net.pairs.parameters())
    assert all("pairs."+name in net.state_dict() for name, _ in net.pairs.named_parameters())
    assert "null_infer_offset" in net.state_dict()
    assert enc is None or all(id(p) not in ids for p in enc.parameters())
    try:
        net.baseline(Sample({**sample.x, "D": sample.x["D"][:-1]}))
    except ValueError:
        pass
    else:
        raise AssertionError("Misaligned stream lengths were accepted")
    net.eval()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # uncalibrated by design here
        with torch.no_grad():
            for policy in ("P1", "P2"):
                base = torch.stack([net.baseline(s) for s in samples])
                null, _ = net(samples, target=3, policy=policy, force_null=True)
                torch.testing.assert_close(null, base, atol=0, rtol=0)
                y, r = net(samples, target=3, policy=policy)
                y2, r2 = net(samples, target=3, policy=policy)
                assert torch.equal(y, y2) and r == r2
            # Force the non-NULL evaluation branch even when the offset favors NULL.
            net.w0.bias.fill_(-100)
            active, logs = net(samples, target=3)
            assert torch.isfinite(active).all() and not torch.equal(active, base)
            chosen = [(m, partner) for log in logs for (m, _), (_, partner) in log.items()]
            assert all(p is not None for _, p in chosen), "forced branch still returned NULL"
            assert all(p[0] != m for m, p in chosen), "routed to its own modality"
            net.w0.bias.zero_()
    print("Both policies: forced-NULL error 0, deterministic inference, active branch OK")
    # Accumulate over several stochastic draws. Only selected corrections
    # receive direct attention-weight gradients on a given forward pass.
    before = {k: p.detach().clone() for k, p in net.pairs.named_parameters()}
    net.train()
    opt.zero_grad(set_to_none=True)
    counts = {name: 0 for name in net.pairs}
    for step in range(6):
        pred, logs = net(samples, target=3, policy=("P1", "P2")[step % 2],
                         tau=temperature(step, 6))
        assert pred.shape == (2, 1) and torch.isfinite(pred).all()
        for log in logs:
            for (m, _), (_, partner) in log.items():
                if partner is not None:
                    counts[f"{m}__{partner[0]}"] += 1
        (F.mse_loss(pred, pred.new_tensor([[0.25], [-0.75]])) / 6).backward()
    assert min(counts.values()) > 0, counts
    for name, p in net.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), name
        if name.startswith(("pairs.", "WQ.", "WK.", "w0.", "P.")):
            assert p.grad.abs().sum().item() > 0, name
    opt.step()
    changed = [k for k, p in net.pairs.named_parameters() if not torch.equal(p, before[k])]
    assert len(changed) == 24, changed
    assert enc is None or all(p.grad is None for p in enc.parameters())
    print("Non-NULL selections by ordered pair:", counts)
    print("PASS: router gradients, 24/24 attention matrices changed after AdamW (no decay).")
    print("Routing calibration at a realistic block count:")
    uncal, cal = _check_routing_calibration(widths)
    print("PASS: uncalibrated inference is detected and corrected.")
    pair = (enc.pair("AUGGCU"*4, "MA"*5) if enc is not None else
            Sample({"R": torch.randn(24, widths["R"]), "P": torch.randn(10, widths["P"])}))
    pair_net = Section4(pair.widths)
    logits, _ = pair_net([pair], target=5)
    F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits)).backward()
    assert pair_net.WQ.weight.grad.abs().sum() > 0
    pair_net.calibrate_null_offset([pair], target=5)
    pair_net.eval()
    with torch.no_grad():
        null, _ = pair_net.forward_one(pair, target=5, force_null=True)
        torch.testing.assert_close(null, pair_net.baseline(pair), rtol=0, atol=0)
    print("PASS: separate R/P readout, unequal lengths, gradient and NULL checks.")
    print("These checks do not measure predictive accuracy.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pretrained", action="store_true", help="download pinned HF checkpoints")
    group.add_argument("--local-root", help="trusted local checkpoint folders nt/, rna/, esm/")
    args = parser.parse_args()
    self_test(args.pretrained, args.local_root)
