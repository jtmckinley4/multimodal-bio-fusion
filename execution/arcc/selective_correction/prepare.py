"""Create a separate, checksummed offline upload. This command never submits jobs."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
REV = "38db2fa7abb8269f64b0001a087a334e05f7de0f"


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(destination, regbn):
    if destination.exists():
        raise FileExistsError("Use an empty new destination")
    if (
        subprocess.check_output(["git", "-C", str(regbn), "rev-parse", "HEAD"], text=True).strip()
        != REV
    ):
        raise ValueError("Checkout the recorded RegBN revision")
    destination.mkdir(parents=True)
    files = list((ROOT / "Code/shared_code").rglob("*.py"))
    files.extend((ROOT / "Code/stage4/data/pairs/rpi2241").glob("*.*"))
    files.extend(
        [ROOT / "datasets" / name for name in ("E.Coli_proteins.csv", "mRNA_Stability.csv")]
    )
    files.extend(
        [
            ROOT / "execution/arcc/partner_tasks/input-identity.json",
            ROOT / "execution/arcc/requirements.txt",
            HERE / "run.py",
            ROOT / "datasets/GTEx_pilot.csv",
            HERE / "README.md",
            HERE / "pilot.sbatch",
        ]
    )
    for src in files:
        dst = destination / src.resolve().relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".sbatch":
            dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
        else:
            shutil.copyfile(src, dst)
    vendor = destination / "third_party/regbn"
    vendor.mkdir(parents=True)
    for file in ("RegBN.py", "RegBN_kwargs.py", "README.md"):
        content = subprocess.check_output(["git", "-C", str(regbn), "show", REV + ":" + file])
        (vendor / file).write_bytes(content)
    (vendor / "revision.txt").write_text(REV + "\n")
    (destination / "outputs/logs").mkdir(parents=True)
    paths = sorted(p for p in destination.rglob("*") if p.is_file())
    (destination / "SHA256SUMS").write_text(
        "".join(f"{checksum(p)}  {p.relative_to(destination).as_posix()}\n" for p in paths),
        encoding="utf8",
        newline="\n",
    )
    print(f"Prepared {len(paths)} files. No caches or model results copied.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("destination", type=Path)
    cli.add_argument("--regbn", type=Path, required=True)
    args = cli.parse_args()
    prepare(args.destination, args.regbn)
