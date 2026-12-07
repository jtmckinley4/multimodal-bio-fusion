"""Build the GTEx pilot's frozen token caches, so a fit can start from the published table.

``isoformer.GTExStreams.open`` reads caches that already exist. The pilot's caches are not in
this repository, because ``Code/*/embeddings/`` is untracked, so anything that fits on GTEx
away from the machine the pilot ran on has to extract them first. That extraction lived in the
cells of the [frozen pilot reference](../../stage3/gtex_frozen_fusion_reference.ipynb), where
only that notebook could reach it; this module is the same work as a function, so the recipe
and the notebook call one implementation.

What it does and does not carry over from those cells:

* **The crops are the pilot's and are passed in, not defaulted here.** DNA is kept whole, RNA
  keeps its 3' suffix and protein its N-terminal prefix. Which end is kept is a decision about
  the biology, and a module that silently chose one would make a later fit incomparable with
  the pilot's.
* **The token budget is checked before an encoder is loaded.** The sixmer estimate is
  preliminary, as the notebook says: extraction checks the real tokenization. The point of
  checking first is that a crop too long for an encoder should fail on a login node in a
  second rather than on a GPU an hour in.
* **The legacy branch is left behind.** The notebook can summarize a historical cache and
  verify it against a reviewed reconstruction record, which exists for caches this repository
  no longer has. Extraction from the published table needs none of that, and carrying it here
  would mean two routes to a cache with one of them untestable.

Extraction is resumable and verified by ``token_embeddings``: a complete cache is read rather
than rebuilt, so running this twice loads no encoder the second time.
"""

from __future__ import annotations

from pathlib import Path

from .. import datasets as datasets_module
from ..encoders import ENCODERS, encoder_input, protein_input
from . import isoformer, token_embeddings

# The pilot's own crops and the content-token budget of each encoder it froze.
PILOT_CROP = {"dna": None, "rna": 12_000, "prot": 1_022}
PILOT_CONTEXT = {"ntv2_100m": 2_048, "esm2_150m": 1_022}


def stream_texts(rows, modality, crop):
    """One stream's encoder inputs, cropped as the pilot cropped them.

    Returns the texts and how many rows the crop shortened, which belongs beside a result:
    a score on cropped inputs is a score on what the encoder was shown.
    """
    column = isoformer.STREAM_COLUMN[modality]
    encoder = ENCODERS[isoformer.STREAM_ENCODER[modality]]
    raw = rows[column].astype(str).str.strip().str.upper()
    limit = crop[modality]
    if limit is None:
        kept = raw
    elif modality == "rna":
        kept = raw.str[-limit:]        # the pilot keeps the RNA 3' suffix
    else:
        kept = raw.str[:limit]
    shortened = int((raw.str.len() > (limit or 10 ** 9)).sum())
    texts = [protein_input(encoder, sequence) if encoder.modality == "protein"
             else encoder_input(encoder, sequence) for sequence in kept]
    return texts, shortened


def content_tokens(texts, encoder_key):
    """The notebook's preliminary estimate of the longest input, in content tokens.

    A protein encoder reads one residue per token; a nucleotide encoder here reads sixmers.
    Extraction checks the real tokenization, so this is a cheap gate and not a measurement.
    """
    longest = max(len(text.replace(" ", "")) for text in texts)
    if ENCODERS[encoder_key].modality == "protein":
        return longest
    return longest // 6 + longest % 6


def check_budget(texts, encoder_key, context=None):
    """Refuse a crop the encoder cannot read, before any weights are loaded."""
    context = PILOT_CONTEXT if context is None else context
    estimated = content_tokens(texts, encoder_key)
    budget = context[encoder_key]
    if estimated > budget:
        raise ValueError(f"{encoder_key}: the longest input is about {estimated:,} content "
                         f"tokens, over the {budget:,} the encoder accepts; lower the crop")
    return estimated


def prepare_caches(rows, cache_root, *, key="gtex_pilot", crop=None, context=None,
                   device="cpu", verification=None, log=print):
    """Extract or reuse all three pilot caches and return the opened stream set.

    The caller owns the result and closes it, as it does for ``GTExStreams.open``.
    """
    crop = PILOT_CROP if crop is None else crop
    caches, summaries = {}, {}
    streams = isoformer.GTExStreams(key, rows, caches,
                                    tuple(datasets_module.GTEX_TISSUES))
    try:
        for modality in isoformer.MODALITIES:
            encoder_key = isoformer.STREAM_ENCODER[modality]
            texts, shortened = stream_texts(rows, modality, crop)
            estimated = check_budget(texts, encoder_key, context)
            directory = Path(cache_root) / key / f"{modality}_{encoder_key}"
            cache, computed = token_embeddings.extract(
                ENCODERS[encoder_key], texts, directory, device, verification=verification)
            caches[modality] = cache
            summaries[modality] = {"encoder": encoder_key, "rows": len(cache),
                                   "width": cache.width, "cropped_rows": shortened,
                                   "crop": crop[modality],
                                   "estimated_content_tokens": estimated,
                                   "extracted": bool(computed)}
            if log is not None:
                log(f"  {modality} through {encoder_key}: {len(cache):,} rows, width "
                    f"{cache.width}, {shortened:,} cropped to {crop[modality]}, "
                    f"{'extracted' if computed else 'already complete'}")
        streams.check()
        return streams, summaries
    except BaseException as error:
        try:
            streams.close()
        except BaseException as cleanup:
            if hasattr(error, "add_note"):
                error.add_note(f"GTEx cache cleanup also failed: {cleanup!r}")
        raise


def pilot_rows(data_dir=None):
    """The published pilot table, read the way the streams expect it."""
    import pandas as pd

    directory = Path(data_dir or datasets_module.DEFAULT_DATA_DIR)
    return pd.read_csv(directory / isoformer.GTEX_PILOT)
