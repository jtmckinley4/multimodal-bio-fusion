"""Build the ROBIN RNA-and-ligand tables from its small-molecule microarray results.

Every partner table so far pairs two biological polymers, or a protein with a drug-like
ligand. ROBIN is the pair the plan's Part C asks for and the project does not yet hold: a
structured RNA against a small molecule, with the label measured rather than curated.

**What the release holds.** Yazdani et al. screened a library of 24,572 compounds against 36
nucleic acid targets on small-molecule microarrays and published the full result under an MIT
license. Two files carry everything the hit-call table needs, and a third carries the signal
those calls were made from:

* ``SMM_Sequence_Table_hit_rates.csv``, one row per target: its sequence, whether it is RNA or
  DNA, and its structure class (G-quadruplex, hairpin, pseudoknot, three-way junction, triple
  helix).
* ``SMM_Target_Hits.csv``, one row per compound: its SMILES string and one column per target
  holding 1 for a hit, 0 for a screened non-hit, and nothing where that compound was not
  screened against that target.
* ``SMM_Zscore_CV.csv``, one row per compound again: three columns per target holding the
  Z-score the calls were thresholded on (``Z_final``), a second Z-score of the treated spots
  alone (``Z_score_treated``), and the coefficient of variation of the treated replicate
  spots in percent (``CV_treated``).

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

**The signal table keeps the measurement the calls discard.** ``build_robin_signal`` builds a
second table over the same targets, sequences and groups whose label is ``Z_final`` itself:
one continuous value per screened pair, where the hit-call table keeps one bit. It is an
``affinity``-kind table only in the sense ``PairFrame`` gives that word, a continuous label
scored by rank correlation. Its endpoint is named as a microarray Z-score because that is
what it is: array signal in standard deviations, not a binding constant, and under the null
of no binding it is unit-variance noise, so most of its variance is not there to be
explained. Every row carries ``measured_positive`` provenance, as the other continuous tables
do, meaning only that the value was measured.

**The hit calls are not the threshold alone, and the rest of the rule is recoverable.** The
release thresholds ``Z_final`` at 3, and every called hit is at or above it, but 1,575 screened
pairs reach that threshold and are called non-hits, so a further criterion is at work and the
release does not state it. On this release every one of the 567,442 RNA calls is reproduced,
with no disagreement in either direction, by requiring ``Z_final`` and ``Z_score_treated`` both
to reach 3 and ``CV_treated`` to lie from 0 up to 130. ``rule_differs`` counts the exceptions
again at every build, so a later release that breaks the rule is reported rather than assumed
away. That is an observation about the published numbers, not a rule the authors state.

**Which pairs the signal table keeps follows from that rule.** The treated spots are
replicated, and ``CV_treated`` is their standard deviation over their mean, in percent. Two
replicates can disagree by at most 141% of a positive mean, so a larger magnitude says little,
and a negative CV says the mean itself sat at or below background: 215,142 of the screened RNA
pairs have one. The recovered rule excludes exactly those pairs and those above 130, which is
the release's own judgment about which measurements it would act on. The signal table keeps the
same set, so the cap is the release's rather than this project's, every pair the release calls
a hit is in the table, and the calls are exactly the pairs in it whose two Z-scores both reach
3. A pair whose CV is missing cannot be shown to pass and is left out with the rest. Because CV
divides by the mean, that criterion removes low-signal pairs more often than high-signal ones,
which is selection on the label: the mean label kept and removed is recorded so it can be read
rather than assumed.
"""

from __future__ import annotations

import hashlib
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
# The signal file: three columns per target, each named by the target and one of these.
SIGNAL_FILE = "SMM_Zscore_CV.csv"
SIGNAL_SUFFIXES = {"z": "_Z_final", "z_treated": "_Z_score_treated", "cv": "_CV_treated"}
# What a label of the signal table is. It names a statistic of the array, not an affinity.
SIGNAL_ENDPOINT = "microarray Z-score (Z_final)"
# The threshold the release states for a hit, and the CV bound that, with the same threshold
# on the treated Z-score, reproduces its calls. The bound is observed, not published.
CALL_Z = 3.0
CALL_CV = 130.0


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


def read_signal(path):
    """The continuous screen: per target, a compound-indexed column of each statistic."""
    table = pd.read_csv(path, dtype={"Name": str})
    for column in ("Name", "Smile"):
        if column not in table.columns:
            raise ValueError(f"{path}: signal file is missing the {column!r} column")
    if table["Name"].duplicated().any():
        raise ValueError(f"{path}: a compound identifier appears twice")
    columns = [column for column in table.columns if column not in ("Name", "Smile")]
    marker = SIGNAL_SUFFIXES["z"]
    targets = [column[: -len(marker)] for column in columns if column.endswith(marker)]
    expected = {target + suffix for target in targets for suffix in SIGNAL_SUFFIXES.values()}
    if not targets or expected != set(columns):
        odd = sorted(expected ^ set(columns))
        raise ValueError(f"{path}: every target needs its {sorted(SIGNAL_SUFFIXES.values())} "
                         f"columns and nothing else; unmatched {odd[:3]}")
    names = table["Name"].to_numpy()
    signal = {}
    for key, suffix in SIGNAL_SUFFIXES.items():
        values = table[[target + suffix for target in targets]].astype(float)
        values.columns = targets
        values.index = names
        signal[key] = values
    smiles = dict(zip(table["Name"], (str(value).strip() for value in table["Smile"])))
    return signal, smiles


def file_sha256(path):
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def group_name(target):
    """The group a target may not be split from: itself, or the target it is a variant of."""
    for suffix in VARIANT_SUFFIXES:
        if target.endswith(suffix) and len(target) > len(suffix):
            return target[: -len(suffix)]
    return target


def readable_targets(targets, screened, biomolecule):
    """The screened targets of one biomolecule, and which of them an encoder can read.

    Both tables take their targets through here, so they keep and drop the same ones. Returns
    the screened targets of that biomolecule in the screen's column order, the sequence of
    each one kept, and a line naming each one dropped.
    """
    unknown = sorted(set(screened) - set(targets))
    if unknown:
        raise ValueError(f"the screen holds {unknown}, which the target table omits")
    modality = MODALITY[biomolecule]
    wanted = [column for column in screened if targets[column]["biomolecule"] == biomolecule]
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
    if not sequences:
        raise ValueError(f"no {biomolecule} target survived the alphabet check")
    return wanted, sequences, dropped


def build_robin_pairs(data_dir, *, biomolecule="RNA", negatives_per_positive=1, seed=0,
                      reliable_negatives=True, name=None):
    """Build one ROBIN table: measured hits, measured non-hits subsampled per target.

    ``negatives_per_positive`` is how many screened non-hits each target contributes for each
    of its hits. One gives a balanced table comparable with the project's other binding
    tables; a larger multiple moves the table towards the screen's own prevalence and is
    recorded either way.

    ``reliable_negatives`` draws those non-hits only from pairs whose treated-spot CV lies
    from zero up to the limit recovered from the release's own hit calls, which is the
    criterion the signal table keeps. It needs the signal file. A negative CV means the mean
    signal sat at or below background, and such a pair cannot show that a compound did not
    bind, only that the measurement failed, so including it would state more than the screen
    measured. The count it removes from the pool is recorded either way.
    """
    if biomolecule not in BIOMOLECULES:
        raise ValueError(f"biomolecule must be one of {BIOMOLECULES}")
    if negatives_per_positive <= 0:
        raise ValueError("a table with no negatives cannot be scored")
    data_dir = Path(data_dir)
    targets = read_targets(data_dir / "SMM_Sequence_Table_hit_rates.csv")
    matrix, smiles = read_hits(data_dir / "SMM_Target_Hits.csv")
    usable = None
    if reliable_negatives:
        signal, signal_smiles = read_signal(data_dir / SIGNAL_FILE)
        if list(signal["cv"].index) != list(matrix.index) or signal_smiles != smiles:
            raise ValueError("the signal file and the hit matrix list different compounds")
        usable = signal["cv"]

    modality = MODALITY[biomolecule]
    wanted, sequences, dropped = readable_targets(targets, matrix.columns, biomolecule)
    kept = [target for target in wanted if target in sequences]

    rng = np.random.default_rng(seed)
    rows, excluded, screened, hits_total, unreliable = [], 0, 0, 0, 0
    for target in kept:
        column = matrix[target].to_numpy(dtype=float)
        compounds = matrix.index.to_numpy()
        scored = ~np.isnan(column)
        excluded += int((~scored).sum())
        screened += int(scored.sum())
        positives = compounds[scored & (column == 1.0)]
        pool = scored & (column == 0.0)
        if usable is not None:
            cv = usable[target].to_numpy()
            with np.errstate(invalid="ignore"):
                reliable = (cv >= 0) & (cv < CALL_CV)   # missing or negative compares False
            unreliable += int((pool & ~reliable).sum())
            pool = pool & reliable
        negatives = compounds[pool]
        hits_total += len(positives)
        if not len(positives):
            raise ValueError(f"{target}: screened with no recorded hit")
        if not len(negatives):
            raise ValueError(f"{target}: no screened non-hit survives the reliability limit")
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
        f"{hits_total / screened:.4f}. " + (
            "Those non-hits are drawn only from pairs whose treated-spot CV lies from 0 up to "
            f"{CALL_CV:g} percent, the limit recovered from the release's own hit calls, which "
            f"leaves out {unreliable} screened non-hits whose measurement cannot show that a "
            "compound did not bind. " if usable is not None else
            "Those non-hits are drawn from every screened non-hit, including pairs whose "
            "treated-spot measurement sat at or below background. ") +
        "Binding here is in vitro, against short synthetic constructs, and is not an "
        "affinity.")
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
        "negative_pool": {
            "reliable_only": bool(reliable_negatives),
            "limit": (f"CV_treated from 0 up to {CALL_CV:g} percent, recovered from the "
                      "release's own hit calls") if reliable_negatives else None,
            "screened_non_hits_excluded": unreliable,
        },
    }
    frame.dropped_records = dropped
    return frame


def build_robin_signal(data_dir, *, biomolecule="RNA", cv_limit=CALL_CV, name=None):
    """Build one continuous ROBIN table: ``Z_final`` for every pair the release would act on.

    A pair is kept when the coefficient of variation of its treated spots lies from zero up to
    ``cv_limit``, in percent, which at the default is the criterion recovered from the
    release's own hit calls. A negative CV means the mean signal sat at or below background,
    and a missing one cannot be shown to pass; both are left out with the rest.
    """
    if biomolecule not in BIOMOLECULES:
        raise ValueError(f"biomolecule must be one of {BIOMOLECULES}")
    cv_limit = float(cv_limit)
    if not cv_limit > 0:
        raise ValueError("the CV limit must be positive; it is a percentage of the mean")
    data_dir = Path(data_dir)
    targets = read_targets(data_dir / "SMM_Sequence_Table_hit_rates.csv")
    matrix, smiles = read_hits(data_dir / "SMM_Target_Hits.csv")
    signal, signal_smiles = read_signal(data_dir / SIGNAL_FILE)
    if list(signal["z"].index) != list(matrix.index) or signal_smiles != smiles:
        raise ValueError("the signal file and the hit matrix list different compounds")
    if set(signal["z"].columns) != set(matrix.columns):
        raise ValueError("the signal file and the hit matrix screen different targets")

    modality = MODALITY[biomolecule]
    wanted, sequences, dropped = readable_targets(targets, matrix.columns, biomolecule)
    kept = [target for target in wanted if target in sequences]
    compounds = matrix.index.to_numpy()
    blocks = []
    counts = dict.fromkeys(
        ("screened", "unscreened", "cv_missing", "cv_negative", "removed", "hits", "threshold",
         "threshold_non_hit", "hits_below_threshold", "rule_differs", "kept_hits",
         "kept_threshold", "kept_threshold_non_hit"), 0)
    label_sum = {"kept": 0.0, "removed": 0.0}
    for target in kept:
        hit = matrix[target].to_numpy(dtype=float)
        z = signal["z"][target].to_numpy()
        z_treated = signal["z_treated"][target].to_numpy()
        cv = signal["cv"][target].to_numpy()
        scored = ~np.isnan(hit)
        if (scored != ~np.isnan(z)).any():
            # A Z-score without a call, or a call without one, means the two files describe
            # different screens of this target, and no cap can reconcile that.
            raise ValueError(f"{target}: the signal file and the hit matrix disagree on "
                             "which compounds were screened")
        with np.errstate(invalid="ignore"):
            # A missing or negative CV compares False, which is what leaves it out.
            within = scored & (cv >= 0) & (cv < cv_limit)
            threshold = scored & (z >= CALL_Z)
            rule = threshold & (z_treated >= CALL_Z) & (cv >= 0) & (cv < CALL_CV)
        called = scored & (hit == 1.0)
        counts["screened"] += int(scored.sum())
        counts["unscreened"] += int((~scored).sum())
        counts["cv_missing"] += int((scored & np.isnan(cv)).sum())
        with np.errstate(invalid="ignore"):
            counts["cv_negative"] += int((scored & (cv < 0)).sum())
        counts["removed"] += int((scored & ~within).sum())
        counts["hits"] += int(called.sum())
        counts["threshold"] += int(threshold.sum())
        counts["threshold_non_hit"] += int((threshold & ~called).sum())
        counts["hits_below_threshold"] += int((called & ~threshold).sum())
        counts["rule_differs"] += int((scored & (rule != called)).sum())
        counts["kept_hits"] += int((within & called).sum())
        counts["kept_threshold"] += int((within & threshold).sum())
        counts["kept_threshold_non_hit"] += int((within & threshold & ~called).sum())
        label_sum["kept"] += float(z[within].sum())
        label_sum["removed"] += float(z[scored & ~within].sum())
        if not within.any():
            raise ValueError(f"{target}: no screened pair lies from 0 up to the CV limit of "
                             f"{cv_limit:g}")
        blocks.append(pd.DataFrame({"left": target, "right": compounds[within].astype(str),
                                    "label": z[within]}))

    table = pd.concat(blocks, ignore_index=True)
    table["provenance"] = "measured_positive"
    table["endpoint"] = SIGNAL_ENDPOINT
    ligands = {compound: smiles[compound] for compound in sorted(set(table["right"]))}
    empty = sorted(compound for compound, text in ligands.items() if not text)
    if empty:
        raise ValueError(f"{len(empty)} kept compounds have no SMILES string, first {empty[0]}")
    left_groups = {target: "target:" + group_name(target) for target in sequences}
    frame = PairFrame(name or f"robin-{biomolecule.lower()}-signal", table, sequences, ligands,
                      left_groups, _groups(ligands), "affinity", modality, "ligand")
    pairs_kept = int(len(table))
    frame.note = (
        f"Small-molecule microarray Z-score (Z_final) for {len(kept)} {biomolecule} targets "
        f"against a {len(matrix)}-compound library, one value per screened pair whose "
        f"treated-spot CV lies from 0 up to {cv_limit:g} percent, which removes "
        f"{counts['removed']} of {counts['screened']} screened pairs. At the default limit "
        "that criterion is the release's own, recovered from its hit calls, so every pair it "
        f"calls a hit is here ({counts['kept_hits']} of {counts['hits']}) and the calls are "
        "exactly the pairs whose two Z-scores both reach "
        f"{CALL_Z:g}. The label is array signal in standard deviations and is not an "
        "affinity.")
    frame.construction = {
        "source": "ROBIN small-molecule microarray release (Yazdani et al., MIT license)",
        "signal_file": {"name": SIGNAL_FILE,
                        "sha256": file_sha256(data_dir / SIGNAL_FILE)},
        "biomolecule": biomolecule,
        "label": "Z_final, as published, one value per pair",
        "targets_screened": len(wanted),
        "targets_kept": len(kept),
        "library_compounds": int(len(matrix)),
        "screened_pairs": counts["screened"],
        "unscreened_pairs_excluded": counts["unscreened"],
        "reliability": {
            "column": "CV_treated, percent",
            "kept_when": f"from 0 up to {cv_limit:g}",
            "cv_limit": cv_limit,
            "declared_by": ("the release, recovered from its own hit calls and counted again "
                            "here" if cv_limit == CALL_CV else
                            "this project; the release's own limit is " + f"{CALL_CV:g}"),
            "negative_cv_pairs_removed": counts["cv_negative"],
            "pairs_removed": counts["removed"],
            "of_which_cv_missing": counts["cv_missing"],
            "pairs_kept": pairs_kept,
            "mean_label_kept": round(label_sum["kept"] / pairs_kept, 4),
            "mean_label_removed": (round(label_sum["removed"] / counts["removed"], 4)
                                   if counts["removed"] else None),
            "share_at_threshold_kept": round(counts["kept_threshold"] / pairs_kept, 6),
            "share_at_threshold_screened": round(counts["threshold"] / counts["screened"], 6),
        },
        "hit_calls": {
            "published_threshold": f"Z_final of at least {CALL_Z:g}",
            "further_criterion": "applied by the release and not published",
            "screened": {"called_hits": counts["hits"],
                         "at_threshold": counts["threshold"],
                         "at_threshold_called_non_hit": counts["threshold_non_hit"],
                         "called_hits_below_threshold": counts["hits_below_threshold"]},
            "in_this_table": {"called_hits": counts["kept_hits"],
                              "at_threshold": counts["kept_threshold"],
                              "at_threshold_called_non_hit":
                                  counts["kept_threshold_non_hit"]},
            "observed_rule": {
                "rule": f"Z_final >= {CALL_Z:g} and Z_score_treated >= {CALL_Z:g} and "
                        f"0 <= CV_treated < {CALL_CV:g}",
                "screened_pairs_where_rule_and_call_differ": counts["rule_differs"],
                "standing": "counted on this release at build time; not stated by its authors",
            },
        },
        "group_rule": "target name without a _wt, _mut, _SS or _MeA suffix; ligands by exact "
                      "SMILES",
    }
    frame.dropped_records = dropped
    return frame


def call_agreement(signal, binary):
    """How a hit-call table built from the same release sits against a signal table.

    At the default CV limit the signal table keeps every pair the release would act on, so no
    called hit is missing from it and the three counts below are the check on that: the first
    two are zero when the hit-call table's pairs are all present, and the third counts pairs
    the hit-call table labels non-hits while the signal table puts them at the published
    threshold. A sampled hit-call table draws its non-hits from the same screened pairs, so one
    can still fall outside a tightened limit; the counts say so rather than assuming it.
    """
    labels = dict(zip(zip(signal.pairs["left"], signal.pairs["right"]),
                      signal.pairs["label"].astype(float)))
    record = {"table": binary.name, "pairs": int(len(binary.pairs)),
              "hits_absent_from_signal_table": 0, "non_hits_absent_from_signal_table": 0,
              "non_hits_at_threshold_in_signal_table": 0}
    for left, right, label in zip(binary.pairs["left"], binary.pairs["right"],
                                  binary.pairs["label"]):
        value = labels.get((left, right))
        if value is None:
            record["hits_absent_from_signal_table" if label == 1
                   else "non_hits_absent_from_signal_table"] += 1
        elif label == 0 and value >= CALL_Z:
            record["non_hits_at_threshold_in_signal_table"] += 1
    return record


def main_signal(data_dir, out_dir, cv_limit=CALL_CV):
    """Build the continuous RNA table, set it against the hit-call table, and report both."""
    from .pair_sources import describe, write_pair_dataset

    frame = build_robin_signal(data_dir, biomolecule="RNA", cv_limit=float(cv_limit))
    # The hit-call table as tracked: balanced one to one under sampling seed 0.
    frame.construction["hit_calls"]["hit_call_table"] = call_agreement(
        frame, build_robin_pairs(data_dir, biomolecule="RNA"))
    metadata = write_pair_dataset(frame, Path(out_dir) / frame.name)
    summary = metadata["summary"]
    print(f"{frame.name}: {summary['pairs']} pairs, {summary['endpoint']}, "
          f"range {summary['label_range']}, mean {summary['label_mean']}, "
          f"sd {summary['label_sd']}")
    print(f"  {summary['left_entities']} targets in {summary['left_groups']} groups, "
          f"{summary['right_entities']} compounds in {summary['right_groups']} groups")
    print(f"  reliability: {frame.construction['reliability']}")
    print(f"  hit calls: {frame.construction['hit_calls']}")
    print(f"  dropped targets: {frame.dropped_records}")
    return describe(frame)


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

    # "signal" as the first argument builds the continuous table; anything else is the
    # hit-call table's source folder.
    if sys.argv[1:2] == ["signal"]:
        main_signal(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
