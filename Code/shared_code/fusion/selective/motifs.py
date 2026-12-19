"""Fixed FIMO scans on encoder-visible sequence only. No labels or split-dependent fitting."""

import csv
import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from .inputs import digest

ALPHABETS = {"D": "ACGT", "R": "ACGU", "P": "ACDEFGHIKLMNPQRSTVWY"}


def merge(spans):
    merged = []
    for a, b in sorted(spans):
        if merged and a < merged[-1][1]:
            merged[-1][1] = max(b, merged[-1][1])
        else:
            merged.append([a, b])
    return merged


def parse_hits(lines, sequences, threshold):
    """FIMO reports one-based inclusive positions even for reverse strand matches."""
    reader = csv.DictReader(
        (line for line in lines if line.strip() and not line.startswith("#")),
        delimiter="\t",
    )
    if not {"sequence_name", "start", "stop", "p-value"} <= set(
        reader.fieldnames or []
    ):
        raise ValueError("Expected FIMO 5 tabular output")
    hits = {k: [] for k in sequences}
    for hit in reader:
        key = hit["sequence_name"]
        a, b = sorted((int(hit["start"]), int(hit["stop"])))
        p = float(hit["p-value"])
        if key not in hits or not 1 <= a <= b <= len(sequences[key]) or not 0 <= p <= 1:
            raise ValueError("Invalid FIMO sequence, coordinates or probability")
        if p <= threshold:
            hits[key].append((a - 1, b))
    return {k: merge(v) for k, v in hits.items()}


def scan(sequences, modality, library, threshold, executable):
    alphabet = re.search(
        r"(?m)^ALPHABET\s*=\s*(\w+)", library.read_text(encoding="utf8")
    )
    if not alphabet or alphabet[1] != ALPHABETS[modality]:
        raise ValueError(
            f"Use a MEME-format {modality} library with ALPHABET= {ALPHABETS[modality]}"
        )
    with tempfile.TemporaryDirectory() as tmp:
        fasta = Path(tmp) / "sequences.fa"
        with fasta.open("w", encoding="ascii") as f:
            for key, seq in sequences.items():
                if not seq or not re.fullmatch("[A-Z]+", seq):
                    raise ValueError("Invalid sequence alphabet")
                f.write(f">{key}\n{seq}\n")
        cmd = [executable, "--text", "--thresh", str(threshold)]
        if modality == "R":
            cmd.append("--norc")
        with tempfile.TemporaryFile(mode="w+", encoding="utf8") as output:
            subprocess.run([*cmd, str(library), str(fasta)], stdout=output, check=True)
            output.seek(0)
            return parse_hits(output, sequences, threshold)


def sequence_digest(data):
    checksum = hashlib.sha256()
    for i in range(len(data.labels)):
        checksum.update(json.dumps(data.texts(i), sort_keys=True).encode() + b"\n")
    return checksum.hexdigest()


def annotate(data, libraries, threshold, destination, provenance):
    """Scan each distinct sequence once. Empty hits keep the row and uniform cuts."""
    if (
        not libraries
        or not provenance.strip()
        or not 0 < threshold <= 1
        or not math.isfinite(threshold)
    ):
        raise ValueError(
            "Supply fixed libraries, provenance and a probability threshold"
        )
    if destination.exists():
        raise FileExistsError(destination)
    exe = shutil.which("fimo")
    if not exe:
        raise FileNotFoundError("Install FIMO 5 before generating annotations")
    rows = {str(i): {} for i in range(len(data.labels))}
    sources = {}
    for item in libraries:
        m, sep, path = item.partition("=")
        if not sep or m in sources or m not in data.texts(0):
            raise ValueError(
                "Supply one library per available stream as R=path, P=path or D=path"
            )
        library = Path(path)
        sources[m] = {"file": library.name, "sha256": digest(library)}
        unique, keys = {}, []
        for i in range(len(rows)):
            seq = data.texts(i)[m]
            keys.append(unique.setdefault(seq, f"s{len(unique)}"))
        hits = scan({k: v for v, k in unique.items()}, m, library, threshold, exe)
        if digest(library) != sources[m]["sha256"]:
            raise ValueError("Motif library changed during scan")
        for i, k in enumerate(keys):
            rows[str(i)][m] = {"motifs": hits[k]}
    record = dict(
        source=data.evidence["source"],
        available_at_inference=True,
        provenance=provenance,
        scanner="FIMO",
        sequences=sequence_digest(data),
        executable_sha256=digest(exe),
        threshold=threshold,
        libraries=sources,
        rows=rows,
    )
    with destination.open("x", encoding="utf8") as f:
        json.dump(record, f, allow_nan=False)
