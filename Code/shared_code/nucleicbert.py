"""Load the released NucleicBERT encoder for frozen token extraction.

The architecture and vocabulary follow the Apache-2.0 KIT-MBS release.
https://github.com/KIT-MBS/NucleicBERT/blob/main/nucleicbert/models/bert.py
https://github.com/KIT-MBS/NucleicBERT/blob/main/nucleicbert/tokenizers/noncoding_seqs.json
Checkpoint v1.0.0 is published at https://zenodo.org/records/16989562.
"""

import hashlib
import os
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn


CONTEXT_LIMIT = 1024
HIDDEN_SIZE = 1024
CHECKPOINT_MD5 = "170a248d9e82dc9707c00ee7b4e0ac8d"

# The author's lowercase single-character vocabulary has no BPE merges.
_VOCAB = {
    token: index
    for index, token in enumerate(
        ("[PAD]", "[UNK]", "[MASK]", "[CLS]", "[SEP]", "\n", *"abcdfghikmnrstuvwxy")
    )
}


def verify_checkpoint(path=None):
    """Resolve the staged checkpoint and compare its bytes to the Zenodo release."""
    if path is None:
        path = os.environ.get("NUCLEICBERT_CHECKPOINT")
    if not path:
        raise ValueError("Set NUCLEICBERT_CHECKPOINT to the staged Zenodo pretrained.pt.")
    checkpoint = Path(path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"NucleicBERT checkpoint is missing: {checkpoint}")
    digest = hashlib.md5(usedforsecurity=False)
    with checkpoint.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != CHECKPOINT_MD5:
        raise ValueError(f"NucleicBERT checkpoint does not match Zenodo record 16989562: {checkpoint}")
    return checkpoint


class _Tokenizer:
    """Encode and pad one sequence as the authors did before model inference."""

    cls_token_id = _VOCAB["[CLS]"]
    sep_token_id = _VOCAB["[SEP]"]
    pad_token_id = _VOCAB["[PAD]"]
    model_max_length = CONTEXT_LIMIT

    def __call__(self, text, return_tensors=None):
        if not isinstance(text, str) or not text:
            raise ValueError("NucleicBERT requires one nonempty sequence.")
        if len(text) > self.model_max_length - 2:
            raise ValueError(
                f"NucleicBERT input has {len(text)} characters. At most "
                f"{self.model_max_length - 2} fit with the framing tokens."
            )
        try:
            content = [_VOCAB[base] for base in text.lower()]
        except KeyError as error:
            raise ValueError(f"NucleicBERT vocabulary has no base {error.args[0]!r}.") from error
        ids = [self.cls_token_id, *content, self.sep_token_id]
        ids += [self.pad_token_id] * (self.model_max_length - len(ids))
        if return_tensors is None:
            return {"input_ids": ids}
        if return_tensors != "pt":
            raise ValueError("NucleicBERT supports return_tensors='pt'.")
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def load_tokenizer():
    """Return NucleicBERT's character tokenizer without opening the checkpoint."""
    return _Tokenizer()


class _LearnedPosition(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.pembd = nn.Embedding(context, width)
        # The released state dictionary names both aliases for the same parameter.
        self.pe = self.pembd.weight

    def forward(self, hidden):
        positions = torch.arange(hidden.shape[1], device=hidden.device)
        return hidden + self.pembd(positions)


class _Embedding(nn.Module):
    def __init__(self, width, context):
        super().__init__()
        self.token = nn.Embedding(len(_VOCAB), width)
        self.position = _LearnedPosition(width, context)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids):
        hidden = self.token(input_ids)
        # The published learned position layer already adds its input once.
        return self.dropout(hidden + self.position(hidden))


class _TransformerBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(nn.Linear(width, width * 4), nn.GELU(), nn.Linear(width * 4, width))
        self.norm2 = nn.LayerNorm(width)
        self.dropout = nn.Dropout(0.1)

    def forward(self, hidden, indicator):
        # The authors add the non-padding indicator to Q/K/V before projection.
        # Retain the released computation and its fixed right-padding convention.
        attended = self.attention(
            hidden + indicator, hidden + indicator, hidden + indicator, need_weights=False,
            average_attn_weights=False,
        )[0]
        hidden = self.norm1(hidden + self.dropout(attended))
        return self.norm2(hidden + self.dropout(self.ffn(hidden)))


class _Encoder(nn.Module):
    def __init__(self, width, layers, heads, context):
        super().__init__()
        self.embedding = _Embedding(width, context)
        self.transformer_blocks = nn.ModuleList(_TransformerBlock(width, heads) for _ in range(layers))

    def forward(self, input_ids):
        indicator = input_ids.ne(_VOCAB["[PAD]"]).unsqueeze(-1).float()
        hidden = self.embedding(input_ids)
        for block in self.transformer_blocks:
            hidden = block(hidden, indicator)
        return hidden


class _NucleicBert(nn.Module):
    """Expose backbone states and retain all keys for strict release loading."""

    def __init__(self, width=HIDDEN_SIZE, layers=32, heads=32, context=CONTEXT_LIMIT):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=width)
        self.encoder = _Encoder(width, layers, heads, context)
        self.mlm = nn.Sequential(OrderedDict(linear=nn.Linear(width, len(_VOCAB))))

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.encoder(input_ids))


def load_encoder(encoder, device):
    """Read frozen model weights from the verified local release."""
    if encoder.max_len != CONTEXT_LIMIT:
        raise ValueError("NucleicBERT requires its released 1024-position context.")
    checkpoint = verify_checkpoint()
    model = _NucleicBert()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return load_tokenizer(), model.requires_grad_(False).to(device).eval()
