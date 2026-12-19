"""Full transcripts for the Section 8 comparison. No UTR has a protein partner."""

from pathlib import Path

import numpy as np
import torch

from .. import region_experiment as region
from .inputs import Cohort, digest

TRANSCRIPTS = ("rnahl-human", "translation-efficiency-human", "gtex-pilot")


def gtex(path):
    """Preserve the pilot test split. Select validation by gene within training."""
    import pandas as pd
    from ...datasets import GTEX_TISSUES
    from ..region_inputs import coding_layout

    frame = pd.read_csv(path, keep_default_na=False)
    layouts, keep, exclusions = [], [], []
    for i, row in frame.iterrows():
        left, coding, right = [
            row[k].upper().replace("U", "T") for k in ("5UTR", "CDS", "3UTR")
        ]
        seq = row.RNA.upper().replace("U", "T")
        if not row.gene_id or row.split not in ("train", "test"):
            raise ValueError(
                "GTEx requires gene IDs and the supplied train/test assignments"
            )
        try:
            if (
                seq != left + coding + right
                or not coding
                or len(coding) % 3
                or set(seq) - set("ACGT")
            ):
                raise ValueError("Invalid transcript or CDS coordinates")
            track = np.zeros(len(seq), dtype=np.uint8)
            track[len(left) : len(left) + len(coding) : 3] = 1
            layout = coding_layout(
                seq, track, terminal_stop="mask", supplied_protein=row.Protein
            )
        except ValueError as error:
            exclusions.append((i, str(error)))
            continue
        keep.append(i)
        layouts.append(layout)
    rows = frame.iloc[keep].reset_index(drop=True)
    rows["sequence"] = rows.RNA.str.upper().str.replace("U", "T")
    groups = rows.gene_id.to_numpy()
    train = rows.split.eq("train").to_numpy()
    genes = rows.loc[train, "gene_id"].unique()
    chosen = np.random.default_rng(42).permutation(genes)[
        : int(np.ceil(0.05 * len(genes)))
    ]
    val = train & np.isin(groups, chosen)
    indices = {
        s: np.flatnonzero(mask).tolist()
        for s, mask in (("train", train & ~val), ("val", val), ("test", ~train))
    }
    source = {"sha256": digest(path)}
    identity = dict(
        dataset="gtex-pilot",
        source=source,
        frame_sha256=region._frame_hash(rows),
        groups=groups.tolist(),
        row_ids=keep,
        exclusions=exclusions,
        targets=list(GTEX_TISSUES),
    )
    identity["sha256"] = region._digest(identity)
    cohort = region.RegionCohort(
        "gtex-pilot",
        rows,
        tuple(layouts),
        tuple(keep),
        groups,
        tuple(exclusions),
        identity,
        source,
    )
    return cohort, indices, rows[list(GTEX_TISSUES)].to_numpy(dtype=float)


def prepare(key, directory):
    from ... import mrnabench

    if key == "gtex-pilot":
        return gtex(Path(directory) / "GTEx_pilot.csv")
    frame, source = region.load_local_frame(key, directory)
    mapping, evidence = region.load_local_homology_map(directory)
    cohort = region.prepare_cohort(
        frame,
        key,
        grouping="homology",
        homology_map=mapping,
        unmapped_gene_policy="gene",
        source={**source, "homology_map_sha256": evidence["sha256"]},
    )
    splits = mrnabench.grouped_split(cohort.groups, seed=42, ratios=(0.70, 0.15, 0.15))
    return (
        cohort,
        dict(zip(("train", "val", "test"), (x.tolist() for x in splits))),
        cohort.labels[:, 0],
    )


def transcripts(stack, root, key, directory, extract_device=None):
    """Reuse region-study token caches. Extraction requires a separate explicit action."""
    cohort, indices, labels = prepare(key, directory)
    plans = region.plan_chunks(cohort, window_lengths={"rnafm": 1022, "esm2_8m": 1022})
    sequences = cohort.frame.sequence.tolist()
    layouts = cohort.layouts

    def texts(i):
        return {"R": sequences[i].replace("T", "U"), "P": layouts[i].protein}

    def row(i):
        return {
            m: torch.tensor(
                caches.row_features(enc, i, len(texts(i)[m])), dtype=torch.float32
            )
            for m, enc in (("R", "rnafm"), ("P", "esm2_8m"))
        }

    expression = key == "gtex-pilot"
    evidence = dict(
        source=cohort.identity["sha256"],
        dataset=key,
        input_sha256=cohort.source["sha256"],
        excluded=len(cohort.exclusions),
        plans={k: p.identity["sha256"] for k, p in plans.items()},
        split_seed=42,
    )
    data = Cohort(
        "expression" if expression else "regression",
        labels.shape[1] if expression else 1,
        indices,
        cohort.groups.tolist(),
        labels.tolist(),
        row,
        evidence,
        texts=texts,
        regions=[(x.cds_start, x.cds_end) for x in layouts],
    )
    data.check()
    caches = stack.enter_context(
        region.open_token_caches(
            plans,
            root,
            mode="read" if extract_device is None else "extract",
            device=extract_device,
        )
    )
    evidence["caches"] = {
        k: {
            p.name: digest(p)
            for p in sorted((Path(root) / key / k).iterdir())
            if p.is_file() and p.suffix in {".json", ".npz", ".npy"}
        }
        for k in plans
    }
    return data
