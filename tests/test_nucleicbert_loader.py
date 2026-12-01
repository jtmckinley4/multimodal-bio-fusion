"""Synthetic checks of the NucleicBERT loader without the released weights."""

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Code"))

from shared_code import encoders, nucleicbert
from shared_code.fusion import token_embeddings as tokens


ENCODER = encoders.ENCODERS["nucleicbert"]


class NucleicBertLoaderTests(unittest.TestCase):
    def test_author_token_ids_and_right_padding(self):
        tokenizer = encoders.load_tokenizer(ENCODER)
        ids = tokenizer("ACGuTN", return_tensors="pt")["input_ids"]
        self.assertEqual(tuple(ids.shape), (1, 1024))
        self.assertEqual(ids[0, :8].tolist(), [3, 6, 8, 11, 20, 19, 16, 4])
        self.assertEqual(ids[0, 8:].count_nonzero().item(), 0)
        with self.assertRaisesRegex(ValueError, "At most 1022"):
            tokenizer("A" * 1023)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            tokenizer("AZ")

    def test_maximum_benchmark_row_keeps_every_base_and_reaches_codon_grid(self):
        tokenizer = encoders.load_tokenizer(ENCODER)
        model = nucleicbert._NucleicBert(width=4, layers=0, heads=1).eval()
        states = tokens.token_states("ACU" * 333, tokenizer, model, ENCODER.max_len)
        self.assertEqual(states.shape, (999, 4))
        self.assertEqual(states.dtype, np.float16)
        self.assertEqual(tokens.tokens_for_length(ENCODER, 999), 999)
        self.assertEqual(tokens.grid_resolution(ENCODER.key), "nucleotide")

    def test_encoder_uses_author_attention_and_positional_aliases(self):
        model = nucleicbert._NucleicBert(width=4, layers=1, heads=1, context=6).eval()
        input_ids = torch.tensor([[3, 6, 20, 4, 0, 0]])
        layer = model.encoder.transformer_blocks[0]
        embedding = model.encoder.embedding
        token_vectors = embedding.token(input_ids)
        position_vectors = embedding.position.pembd(torch.arange(6))
        hidden = token_vectors + (token_vectors + position_vectors)
        torch.testing.assert_close(embedding(input_ids), hidden, rtol=0, atol=0)
        shifted = hidden + input_ids.ne(0).unsqueeze(-1).float()
        query, key, value = F.linear(
            shifted, layer.attention.in_proj_weight, layer.attention.in_proj_bias
        ).chunk(3, dim=-1)
        probabilities = (query @ key.transpose(-1, -2) / 2).softmax(dim=-1)
        attended = layer.attention.out_proj(probabilities @ value)
        residual = layer.norm1(hidden + attended)
        expected = layer.norm2(residual + layer.ffn(residual))
        torch.testing.assert_close(model(input_ids).last_hidden_state, expected)

        state = model.state_dict()
        aliases = ("encoder.embedding.position.pe", "encoder.embedding.position.pembd.weight")
        self.assertEqual(state[aliases[0]].data_ptr(), state[aliases[1]].data_ptr())
        self.assertEqual(tuple(state["encoder.embedding.token.weight"].shape), (25, 4))
        self.assertEqual(tuple(state["mlm.linear.weight"].shape), (25, 4))

    def test_requires_checksum_and_loads_weights_only(self):
        content = b"fixture checkpoint"
        digest = hashlib.md5(content, usedforsecurity=False).hexdigest()
        model = nucleicbert._NucleicBert(width=4, layers=0, heads=1, context=6)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "pretrained.pt"
            checkpoint.write_bytes(content)
            with patch.dict("os.environ", {"NUCLEICBERT_CHECKPOINT": str(checkpoint)}):
                with patch.object(nucleicbert.torch, "load") as load:
                    with self.assertRaisesRegex(ValueError, "does not match Zenodo"):
                        encoders.load_encoder(ENCODER, "cpu")
                    load.assert_not_called()
                with (
                    patch.object(nucleicbert, "CHECKPOINT_MD5", digest),
                    patch.object(nucleicbert, "_NucleicBert", return_value=model),
                    patch.object(nucleicbert.torch, "load", return_value=model.state_dict()) as load,
                ):
                    _, frozen = encoders.load_encoder(ENCODER, "cpu")
                    load.assert_called_once_with(checkpoint.resolve(), map_location="cpu", weights_only=True)
                    self.assertFalse(frozen.training)
                    self.assertFalse(any(parameter.requires_grad for parameter in frozen.parameters()))


if __name__ == "__main__":
    unittest.main()
