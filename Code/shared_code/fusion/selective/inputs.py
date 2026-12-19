"""Read existing Newton embeddings without modifying caches or resplitting benchmark rows."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .blocks import align


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass
class Cohort:
    task: str
    outputs: int
    indices: dict
    groups: list
    labels: list
    row: object
    evidence: dict
    texts: object = None
    regions: object = None

    def check(self, *, strict=True):
        seen, groups = set(), set()
        for split in ("train", "val", "test"):
            ids = self.indices[split]
            new = {self.groups[i] for i in ids}
            if not len(ids) or seen.intersection(ids) or len(set(ids)) != len(ids):
                raise ValueError("Missing or duplicated split rows")
            if strict and new & groups:
                raise ValueError("Held-out groups appear in multiple partitions")
            seen.update(ids)
            groups.update(new)
        if seen != set(range(len(self.labels))) or not np.isfinite(self.labels).all():
            raise ValueError("Incomplete cohort or nonfinite labels")


def coding(stack, root, key, rna):
    from ... import datasets
    from .. import blf, grouped_stability, run_identity, token_embeddings

    streams = blf.BenchmarkStreams.open(key, root, {"rna": rna})
    stack.callback(streams.close)
    source = digest(datasets.DEFAULT_DATA_DIR / datasets.DATASETS[key].path)
    verification = token_embeddings.CacheVerification()
    records = {
        m: run_identity.cache_record(Path(root) / key / name, verification=verification)
        for m, name in streams.encoders.items()
    }
    texts = {
        m: token_embeddings.inputs_for_rows(
            blf.ENCODERS[name], streams.rows.sequence.tolist()
        )
        for m, name in streams.encoders.items()
    }
    run_identity._verify_cache_inputs(streams.encoders, records, texts)
    grouped = key == "mrna_stability"
    if grouped:
        streams.rows, record = grouped_stability.build_split(
            streams.rows, source_sha256=source
        )
        streams.split_column = grouped_stability.SPLIT_COLUMN
        groups = record["groups"]
    else:
        groups = [
            hashlib.sha256(str(s).upper().replace("U", "T").encode()).hexdigest()
            for s in streams.rows.sequence
        ]
    indices = {s: streams.split_rows(s).tolist() for s in ("train", "val", "test")}

    def row(i):
        return align(
            *(
                torch.tensor(streams.caches[m][i], dtype=torch.float32)
                for m in ("dna", "rna", "prot")
            ),
            rna,
        )

    overlap = len(
        set(groups[i] for i in indices["train"])
        & set(groups[i] for i in indices["test"])
    )
    data = Cohort(
        streams.task,
        streams.n_outputs,
        indices,
        groups,
        streams.labels.tolist(),
        row,
        dict(
            source=source,
            caches=records,
            encoders=streams.encoders,
            split="grouped" if grouped else "supplied",
            train_test_overlap=overlap,
        ),
    )
    data.texts = lambda i: {
        m: texts[k][i].upper() for m, k in (("D", "dna"), ("R", "rna"), ("P", "prot"))
    }
    data.check(strict=grouped)
    return data


def similarity_screen(sets, k):
    """Nearest training k-mer Jaccard for each unique held-out sequence, without labels."""
    from scipy.sparse import csr_matrix

    vocabulary = {}

    def matrix(strings):
        columns, starts = [], [0]
        for seq in sorted(strings):
            words = {seq[i : i + k] for i in range(max(1, len(seq) - k + 1))}
            columns.extend(
                vocabulary.setdefault(word, len(vocabulary)) for word in sorted(words)
            )
            starts.append(len(columns))
        return columns, starts

    encoded = {s: matrix(strings) for s, strings in sets.items()}
    rows = {
        s: csr_matrix(
            (np.ones(len(cols), dtype=np.int32), cols, starts),
            shape=(len(starts) - 1, len(vocabulary)),
        )
        for s, (cols, starts) in encoded.items()
    }
    summary = {"k": k}
    train = rows["train"]
    for split in ("val", "test"):
        x = rows[split]
        common = (x @ train.T).toarray()
        union = np.asarray(x.sum(axis=1)) + np.asarray(train.sum(axis=1)).T - common
        maximum = (common / union).max(axis=1)
        summary[split] = {
            "sequences": len(maximum),
            "median": float(np.median(maximum)),
            "max": float(maximum.max()),
        }
    return summary


def pairs(stack, root, table, held):
    from .. import entity_embeddings as entities
    from .. import pair_sources, pair_tasks

    frame = pair_sources.read_pair_dataset(table)
    if frame.name != "rpi2241" or held not in ("left", "right"):
        raise ValueError("Choose RNA or protein held out on RPI2241")
    split = pair_tasks.disjoint_split(frame, held_out=held, seed=42)
    from .. import pair_study

    reference = json.loads(
        (
            Path(__file__).resolve().parents[4]
            / "execution/arcc/partner_tasks/input-identity.json"
        ).read_text()
    )
    if (
        pair_study.table_record(frame) != reference["table"]
        or pair_study.split_record(split) != reference["recorded_splits"][held]
    ):
        raise ValueError("RPI2241 table or split differs from the registered reference")
    caches, hashes, limits = {}, {}, {}
    for side, encoder in (("left", "rinalmo"), ("right", "esm2_150m")):
        limits[side] = entities.token_limit(
            entities.encoder_for(frame.modality(side), encoder), 1024
        )
        folder = entities.cache_dir_for(root, frame, side, encoder)
        meta = json.loads((folder / "entities.json").read_text())
        revision = meta["revision"]
        if revision not in (
            reference["extraction_revisions"][side],
            reference["caches"][side]["revision"],
        ):
            raise ValueError("Unexpected encoder revision")
        check = entities.inspect(
            frame.sequences(side),
            folder,
            modality=frame.modality(side),
            encoder=encoder,
            max_tokens=1024,
            revision=revision,
        )
        if check["status"] != "complete":
            raise ValueError(f"{folder}: {check['status']}")
        caches[side] = entities.load(folder)
        stack.callback(caches[side].close)
        if caches[side].names != sorted(frame.sequences(side)):
            raise ValueError("Entity order differs")
        hashes[side] = {p.name: digest(p) for p in folder.iterdir() if p.is_file()}

    def row(i):
        pair = frame.pairs.iloc[i]
        return {
            "R": caches["left"].tokens(pair.left),
            "P": caches["right"].tokens(pair.right),
        }

    indices = {s: ids.tolist() for s, ids in split["indices"].items()}
    seq = frame.sequences(held)
    names = frame.pairs[held].tolist()
    sets = {s: {seq[names[i]] for i in ids} for s, ids in indices.items()}
    if any(
        sets[a] & sets[b]
        for a, b in (("train", "test"), ("train", "val"), ("val", "test"))
    ):
        raise ValueError("Identical held-out partner sequences overlap")
    data = Cohort(
        "binding",
        1,
        indices,
        frame.groups(held).tolist(),
        frame.pairs.label.tolist(),
        row,
        dict(
            held=held,
            similarity=similarity_screen(sets, 6 if held == "left" else 3),
            caches=hashes,
            source={p.name: digest(p) for p in Path(table).iterdir() if p.is_file()},
            split_seed=42,
        ),
    )
    sequences = {side: frame.sequences(side) for side in caches}

    def visible(i):
        pair = frame.pairs.iloc[i]
        result = {}
        for m, side in (("R", "left"), ("P", "right")):
            name = pair[side]
            cache = caches[side]
            seq = sequences[side][name].strip().upper()
            size = int(cache.lengths[cache.index[name]])
            if size != min(len(seq), limits[side]):
                raise ValueError("Verify token coordinates for truncated partners")
            result[m] = seq[:size].replace("T", "U") if m == "R" else seq[:size]
        return result

    data.texts = visible
    data.check()
    return data
