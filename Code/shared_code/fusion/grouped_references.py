"""Read the completed grouped-stability fits in place as gate-study references.

The gate study compares each gate with concatenation and the validation-selected
single trained on the same rows and partitions. On mRNA stability those fits are
the grouped exact-sequence panel, not the published-split Newton results. This
module only reads them: a missing fit returns None and an incompatible fit is an
error, so neither one can start a replacement fit.
"""

import hashlib
import json
from pathlib import Path

from . import grouped_stability, run_identity, train


BENCHMARK = "mrna_stability"
MODELS = ("concat", "mil", "cross", "unimodal:dna", "unimodal:rna", "unimodal-grid:rna",
          "unimodal:prot")
SHARED_FIELDS = ("rows", "targets", "splits", "split_targets")


def fit_spec(bundle, model):
    """Return the grouped-panel fit that serves this encoder combination and model.

    DNA and protein singles do not read the RNA stream, so both encoder
    combinations share one fit of each. The codon-grid RNA single exists for
    RNA-FM only, as in the supplied-split panel.
    """
    if bundle not in grouped_stability.BUNDLES or model not in MODELS:
        raise ValueError("Unknown encoder bundle or grouped reference model.")
    single = model.startswith("unimodal")
    owner = "original" if single and model.split(":", 1)[1] != "rna" else bundle
    matches = [spec for spec in grouped_stability.fit_panel()
               if spec.variant == model and spec.bundle == owner]
    if len(matches) != 1:
        raise ValueError(f"The grouped panel has no {model} fit for the {bundle} encoders.")
    return matches[0]


def _current_inputs_match(data, spec, config, split_record, streams, cache_records):
    """Compare the saved identity with the cohort and caches that are open now."""
    if streams.key != BENCHMARK or streams.split_column != grouped_stability.SPLIT_COLUMN:
        raise ValueError("Grouped references serve the grouped stability cohort only.")
    if set(cache_records) != set(streams.encoders):
        raise ValueError("Supply one cache record for each open stream.")
    saved = data["identity"]
    if dict(streams.encoders) == spec.encoders:
        current = grouped_stability.make_identity(
            streams.rows, split_record, spec, config,
            {streams.encoders[name]: record for name, record in cache_records.items()},
        )
        if saved != current:
            raise ValueError("Grouped reference differs from the currently opened model or inputs.")
        return
    # A DNA or protein single is shared with the other encoder combination. Its
    # unused RNA cache is not open here, so the comparison covers every field the
    # fit depends on: rows, targets, partitions, settings and its own stream.
    current = run_identity.blf_identity(
        rows=streams.rows, benchmark=BENCHMARK, variant=spec.variant, config=config,
        encoders=streams.encoders, caches=cache_records,
        split_column=grouped_stability.SPLIT_COLUMN,
    )
    for name in SHARED_FIELDS:
        if saved["inputs"][name] != current["inputs"][name]:
            raise ValueError(f"Grouped reference {name} differ from current inputs.")
    for name in set(current["model"]) - {"widths"}:
        if saved["model"].get(name) != current["model"][name]:
            raise ValueError(f"Grouped reference model {name} differs from current settings.")
    if saved["loader"] != current["loader"]:
        raise ValueError("Grouped reference loader settings differ.")
    for modality in spec.modalities:
        if (saved["inputs"]["encoders"][modality] != streams.encoders[modality]
                or saved["model"]["widths"][modality] != current["model"]["widths"][modality]
                or saved["inputs"]["caches"][modality] != cache_records[modality]):
            raise ValueError(f"Grouped reference {modality} cache or encoder differs.")


def read_reference(root, bundle, model, seed, config, *, streams=None, cache_records=None):
    """Return one verified grouped fit, or None when that exact fit is absent.

    Root is the grouped result directory that holds ``split.json`` and ``fits``.
    Every call checks the saved record against the saved split and the declared
    panel. Supplying streams and cache_records also checks the inputs open now;
    a reading-only call does not imply that present inputs have been checked.
    """
    if (streams is None) != (cache_records is None):
        raise ValueError("Supply current streams and cache records together.")
    if type(seed) is not int or config.seed != seed:
        raise ValueError("Reference request and training seed differ.")
    spec = fit_spec(bundle, model)
    if config != grouped_stability.config_for(spec, config, seed):
        raise ValueError("The grouped panel fits MIL with entropy 0.01 and every other model with 0.")
    path = grouped_stability.fit_path(root, spec, seed)
    if not path.is_file():
        return None
    split_record = grouped_stability.read_split(Path(root) / "split.json", split_seed=42)
    payload = path.read_bytes()
    data = json.loads(payload)
    grouped_stability.validate_result(data, split_record, spec, config)
    if streams is not None:
        _current_inputs_match(data, spec, config, split_record, streams, cache_records)
    result = train.Result.load(path)
    result.extra_fields["reference_source"] = {
        "path": str(path.resolve()), "sha256": hashlib.sha256(payload).hexdigest(),
        "current_inputs_verified": streams is not None,
    }
    return result
