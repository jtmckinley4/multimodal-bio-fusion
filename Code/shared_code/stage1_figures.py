"""Apply verified Stage 1 composition values to the matching figure snapshot in memory."""
import csv
import hashlib
import itertools
import json
from pathlib import Path


def apply_composition_audit(snapshot, source, dataset):
    """Leave custom snapshots alone. Require the exact parent for the bundled exports."""
    root = Path(__file__).resolve().parents[2] / "docs/figures"
    if source.resolve() != (root / dataset / "results.json").resolve():
        return None
    audit = root / "composition-audit-20261228"
    manifest = json.loads((audit / "manifest.json").read_text())
    # Git may translate line endings between checkouts.
    def checked(path, expected):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        if all(hashlib.sha256(b).hexdigest() != expected for b in (data, data.replace(b"\n", b"\r\n"))):
            raise ValueError(f"Composition audit checksum mismatch for {path}")
        return data.decode("utf8")

    checked(source, manifest["input_sha256"][f"docs/figures/{dataset}/results.json"])
    keys = snapshot["encoder_keys"]

    def rows(name, field, expected):
        data = checked(audit / name, manifest["output_sha256"][name])
        records = [r for r in csv.DictReader(data.splitlines()) if r["dataset"] == dataset]
        if [r[field] for r in records] != expected:
            raise ValueError(f"Unexpected {dataset} rows in {name}")
        return records

    pairs = rows("pairs.csv", "pair", ["|".join(p) for p in itertools.combinations(keys, 2)])
    for field, metric in (("cka", "Linear CKA after control"), ("recall", "Recall@1 after control")):
        matrix = snapshot["similarity"][metric]
        for row in pairs:
            a, b = row["pair"].split("|")
            for x, y in ((a, b), (b, a)):
                matrix["data"][matrix["index"].index(x)][matrix["columns"].index(y)] = float(row[field])
    table = snapshot["retained_tables"]["41" if dataset == "stability" else "23"]
    for row in rows("composition.csv", "encoder", keys):
        label = snapshot["labels"][row["encoder"]]
        table["data"][table["index"].index(label)][table["columns"].index(
            "share of variance explained by composition")] = float(row["whole"])
        if dataset == "stability":
            band = next(b for b in snapshot["band_rows"] if b["encoder"] == label)
            for part in ("top", "rest"):
                band["composition share, " + part] = float(row[part])
    return {"source": audit.name, "sha256": manifest["output_sha256"]}
