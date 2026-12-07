"""Build the ROBIN RNA-and-ligand table from its small-molecule microarray results.

Every partner table so far pairs two biological polymers, or a protein with a drug-like
ligand. ROBIN is the pair the plan's Part C asks for and the project does not yet hold: a
structured RNA against a small molecule, with the label measured rather than curated.

**What the release holds.** Yazdani et al. screened a library of 24,572 compounds against 36
nucleic acid targets on small-molecule microarrays and published the full result under an MIT
license. Two files carry everything this module needs:

* ``SMM_Sequence_Table_hit_rates.csv``, one row per target: its sequence, whether it is RNA or
  DNA, and its structure class (G-quadruplex, hairpin, pseudoknot, three-way junction, triple
  helix).
* ``SMM_Target_Hits.csv``, one row per compound: its SMILES string and one column per target
  holding 1 for a hit, 0 for a screened non-hit, and nothing where that compound was not
  screened against that target.

**The negatives here were measured.** This is what makes ROBIN worth the run. Both RNA tables
the project already has take their negatives from sampling: NPInter's are pairs no source
records, and the matched variant draws them to defeat the degree baseline, but nobody tested
them. A zero in this matrix is a compound that was put on the array against that target and
did not bind. Those rows carry ``measured_negative``, and no sampled negative is added.

**Which zeros are kept is a choice, not a detail.** The screen is 0.6% positive, so the whole
matrix would be 614,666 RNA pairs with 3,742 hits, and average precision read off it would
sit near the positive rate whatever the model did. The negatives are therefore subsampled per
target to a declared multiple of that target's hits, so the two classes are comparable and the
table matches the one-to-one balance of ``dapseq`` and ``npinter-matched``. The screen's true
prevalence is recorded beside the sampling rule, because a precision score on a balanced table
is not a precision score on the screen.

**An unscreened cell is not a negative.** 71,056 of the matrix's cells are empty: five targets
were screened against a fraction of the library. Reading an empty cell as a zero would invent
tens of thousands of measurements, so those pairs are left out of the table entirely and
counted in its metadata.

**Two targets are dropped rather than repaired.** ``RRE2B_MeA`` writes two N6-methyladenosines
as ``(m6A)``, and ``ENE_A9`` is two separate strands joined in one field by the word "and".
Neither is a string an RNA encoder can read as published, and guessing what to feed it would
put an invented sequence into a training set.

**Groups merge a target with its own variants.** A split may not separate sequences that are
one base apart, and this screen contains four such pairs: a wild-type and a point mutant of
KLF6 and of the proline construct, and the short and extended forms of BCL_XL. Group names
drop the ``_wt``, ``_mut``, ``_SS`` and ``_MeA`` suffixes, so those land together, and every
other target stands alone. Compounds group by exact SMILES, since the library lists a few
structures under two identifiers.

**What this table cannot say.** A microarray hit is binding under one assay's conditions, at
one concentration range, against a short synthetic construct folded in vitro. It is not
affinity, and it is not occupancy in a cell.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .pair_sources import _groups, _malformed
from .pair_tasks import PairFrame

# The columns of the hit matrix end in this, and the rest of the name is the target's.
HIT_SUFFIX = "_hit"
# Suffixes that mark a variant of the target before them, which a split may not separate from
# it. Order matters only in that each is tried against the end of the name.
VARIANT_SUFFIXES = ("_wt", "_mut", "_SS", "_MeA")
BIOMOLECULES = ("RNA", "DNA")
MODALITY = {"RNA": "rna", "DNA": "dna"}


def read_targets(path):
    """One row per screened target: its sequence, biomolecule and structure class."""
    table = pd.read_csv(path)
    expected = {"Nucleic Acid Target", "Biomolecule Type", "Structure Type",
                "Sequence (5' to 3')"}
    missing = expected - set(table.columns)
    if missing:
        raise ValueError(f"{path}: target table is missing {sorted(missing)}")
    targets = {}
    columns = ["Nucleic Acid Target", "Biomolecule Type", "Structure Type",
               "Sequence (5' to 3')"]
    for row in table[columns].itertuples(index=False, name=None):
        name, biomolecule, structure, sequence = (str(value).strip() for value in row)
        targets[name] = {"sequence": sequence.upper(), "biomolecule": biomolecule,
                         "structure": structure}
    if len(targets) != len(table):
        raise ValueError(f"{path}: a target name appears twice")
    return targets


def read_hits(path):
    """The compound-by-target matrix: SMILES per compound, and 1, 0 or nothing per cell."""
    table = pd.read_csv(path, dtype={"Name": str})
    for column in ("Name", "Smile"):
        if column not in table.columns:
            raise ValueError(f"{path}: hit matrix is missing the {column!r} column")
    if table["Name"].duplicated().any():
        raise ValueError(f"{path}: a compound identifier appears twice")
    matrix = table.drop(columns=["Name", "Smile"])
    renamed = {}
    for column in matrix.columns:
        if not column.endswith(HIT_SUFFIX):
            raise ValueError(f"{path}: column {column!r} is not a target hit column")
        renamed[column] = column[: -len(HIT_SUFFIX)]
    matrix = matrix.rename(columns=renamed)
    matrix.index = table["Name"].to_numpy()
    present = matrix.to_numpy(dtype=float)
    scored = ~np.isnan(present)
    if not np.isin(present[scored], (0.0, 1.0)).all():
        raise ValueError(f"{path}: a screened cell holds something other than 0 or 1")
    smiles = dict(zip(table["Name"], (str(value).strip() for value in table["Smile"])))
    return matrix, smiles


def group_name(target):
    """The group a target may not be split from: itself, or the target it is a variant of."""
    for suffix in VARIANT_SUFFIXES:
        if target.endswith(suffix) and len(target) > len(suffix):
            return target[: -len(suffix)]
    return target


def build_robin_pairs(data_dir, *, biomolecule="RNA", negatives_per_positive=1, seed=0,
                      name=None):
    """Build one ROBIN table: measured hits, measured non-hits subsampled per target.

    ``negatives_per_positive`` is how many screened non-hits each target contributes for each
    of its hits. One gives a balanced table comparable with the project's other binding
    tables; a larger multiple moves the table towards the screen's own prevalence and is
    recorded either way.
    """
    if biomolecule not in BIOMOLECULES:
        raise ValueError(f"biomolecule must be one of {BIOMOLECULES}")
    if negatives_per_positive <= 0:
        raise ValueError("a table with no negatives cannot be scored")
    data_dir = Path(data_dir)
    targets = read_targets(data_dir / "SMM_Sequence_Table_hit_rates.csv")
    matrix, smiles = read_hits(data_dir / "SMM_Target_Hits.csv")

    unknown = sorted(set(matrix.columns) - set(targets))
    if unknown:
        raise ValueError(f"the hit matrix screens {unknown}, which the target table omits")
    modality = MODALITY[biomolecule]
    wanted = [column for column in matrix.columns
              if targets[column]["biomolecule"] == biomolecule]
    sequences, dropped = {}, []
    for target in wanted:
        sequence = targets[target]["sequence"]
        reading = sequence.replace("T", "U") if modality == "rna" else sequence.replace("U", "T")
        if _malformed(modality, reading):
            # A methylated base written as (m6A), or two strands in one field: not a string an
            # encoder can read, and not something to guess at.
            dropped.append(f"{target}: {sequence}")
            continue
        sequences[target] = reading
    kept = [target for target in wanted if target in sequences]
    if not kept:
        raise ValueError(f"no {biomolecule} target survived the alphabet check")

    rng = np.random.default_rng(seed)
    rows, excluded, screened, hits_total = [], 0, 0, 0
    for target in kept:
        column = matrix[target].to_numpy(dtype=float)
        compounds = matrix.index.to_numpy()
        scored = ~np.isnan(column)
        excluded += int((~scored).sum())
        screened += int(scored.sum())
        positives = compounds[scored & (column == 1.0)]
        negatives = compounds[scored & (column == 0.0)]
        hits_total += len(positives)
        if not len(positives):
            raise ValueError(f"{target}: screened with no recorded hit")
        wanted_negatives = min(len(negatives), negatives_per_positive * len(positives))
        chosen = rng.choice(negatives, size=wanted_negatives, replace=False)
        for compound in positives:
            rows.append((target, str(compound), 1, "measured_positive"))
        for compound in chosen:
            rows.append((target, str(compound), 0, "measured_negative"))

    table = pd.DataFrame(rows, columns=["left", "right", "label", "provenance"])
    ligands = {compound: smiles[compound] for compound in sorted(set(table["right"]))}
    empty = sorted(compound for compound, text in ligands.items() if not text)
    if empty:
        raise ValueError(f"{len(empty)} chosen compounds have no SMILES string, first {empty[0]}")
    left_groups = {target: "target:" + group_name(target) for target in sequences}
    frame = PairFrame(name or f"robin-{biomolecule.lower()}", table, sequences, ligands,
                      left_groups, _groups(ligands), "binding", modality, "ligand")
    frame.note = (
        f"Small-molecule microarray hits for {len(kept)} {biomolecule} targets against a "
        f"{len(matrix)}-compound library. Both labels were measured on the array: a negative "
        f"is a compound screened against that target that did not bind. Negatives are "
        f"subsampled to {negatives_per_positive} per hit of the same target, so the balance "
        f"is the table's and not the screen's, whose hit rate was "
        f"{hits_total / screened:.4f}. Binding here is in vitro, against short synthetic "
        "constructs, and is not an affinity.")
    frame.construction = {
        "source": "ROBIN small-molecule microarray release (Yazdani et al., MIT license)",
        "biomolecule": biomolecule,
        "targets_screened": len(wanted),
        "targets_kept": len(kept),
        "library_compounds": int(len(matrix)),
        "negatives_per_positive": int(negatives_per_positive),
        "sampling_seed": int(seed),
        "measured_hits": int(hits_total),
        "screened_pairs": int(screened),
        "screen_hit_rate": round(hits_total / screened, 6),
        "unscreened_pairs_excluded": int(excluded),
        "group_rule": "target name without a _wt, _mut, _SS or _MeA suffix; ligands by exact "
                      "SMILES",
        "sampled_negatives": 0,
    }
    frame.dropped_records = dropped
    return frame


def main(data_dir, out_dir, biomolecule="RNA", negatives_per_positive=1, seed=0):
    """Build one ROBIN table and report what it holds."""
    from .pair_sources import describe, write_pair_dataset

    frame = build_robin_pairs(data_dir, biomolecule=biomolecule,
                              negatives_per_positive=negatives_per_positive, seed=seed)
    metadata = write_pair_dataset(frame, Path(out_dir) / frame.name)
    summary = metadata["summary"]
    print(f"{frame.name}: {summary['pairs']} pairs, {summary['positives']} measured hits, "
          f"{summary['negatives']} measured non-hits")
    print(f"  {summary['left_entities']} targets in {summary['left_groups']} groups, "
          f"{summary['right_entities']} compounds in {summary['right_groups']} groups")
    print(f"  construction: {frame.construction}")
    print(f"  dropped targets: {frame.dropped_records}")
    return describe(frame)


if __name__ == "__main__":
    import sys

    main(*sys.argv[1:])
