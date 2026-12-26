"""Create a separate, checksummed offline upload. This command never submits jobs."""

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
REV = "38db2fa7abb8269f64b0001a087a334e05f7de0f"
VENDOR_FILES = {
    "RegBN.py": "939c122d431d4b56fa658191e3e1f7f989f5f625fda18f03f09296323790f03f",
    "RegBN_kwargs.py": "d1b97061d9635d28ecf703c2804adf4a8f73a50455c69e2bd0557f61c9a292c0",
    "README.md": "76f15110c2519b288808cfcff7107f67325a64405361dbc3359b4d4cf4bba673",
}


def checksum(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def prepare(destination, regbn=None, workspace="combined", *, central=False):
    if central and workspace not in ("selective-correction", "regbn"):
        raise ValueError("Central packages require separate selective-correction or regbn workspaces")
    if central:
        sys.path.insert(0, str(HERE.parent))
        try:
            from newton_layout import batch_script
        finally:
            sys.path.pop(0)
    if workspace not in ("combined", "selective-correction", "regbn"):
        raise ValueError("Unknown workspace")
    if destination.exists():
        raise FileExistsError("Use an empty new destination")
    offline = workspace == "regbn" and regbn is not None and (regbn / "revision.txt").is_file()
    if offline:
        if (regbn / "revision.txt").read_text().strip() != REV or any(
            checksum(regbn / name) != digest for name, digest in VENDOR_FILES.items()
        ):
            raise ValueError("Offline RegBN sources differ from the pinned revision")
    elif workspace != "selective-correction" and (
        regbn is None or
        subprocess.check_output(["git", "-C", str(regbn), "rev-parse", "HEAD"], text=True).strip()
        != REV
    ):
        raise ValueError("Checkout the recorded RegBN revision")
    destination.mkdir(parents=True)
    if workspace != "combined":
        (destination / "workspace.txt").write_bytes((workspace + "\n").encode())
        folders = ("regbn",) if workspace == "regbn" else (
            "stage0", "selective-attention", "partitioning"
        )
        if not central:
            for folder in folders:
                (destination / "outputs" / folder).mkdir(parents=True)
    shutil.copyfile(HERE.parent / "newton_layout.py", destination / "newton_layout.py")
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
    if workspace != "regbn":
        files.append(HERE / "anchor_controls.py")
    if workspace == "selective-correction":
        files.extend([HERE / "check_attention.py", HERE / "check_attention.sbatch"])
    if workspace in ("regbn", "combined"):
        files.extend([HERE / "benchmark_regbn.py", HERE / "benchmark_regbn.sbatch",
                      HERE / "regbn_checks.py", HERE / "regbn_fit.sbatch"])
    if workspace != "combined":
        files.append(HERE / "check_inputs.sbatch")
    for src in files:
        if workspace == "regbn" and src.name == "GTEx_pilot.csv":
            continue
        dst = destination / src.resolve().relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.suffix == ".sbatch":
            content = src.read_bytes().replace(b"\r\n", b"\n")
            dst.write_bytes(batch_script(content, workspace) if central else content)
        else:
            shutil.copyfile(src, dst)
    if workspace != "selective-correction":
        vendor = destination / "third_party/regbn"
        vendor.mkdir(parents=True)
        for file in VENDOR_FILES:
            content = ((regbn / file).read_bytes() if offline else
                       subprocess.check_output(["git", "-C", str(regbn), "show", REV + ":" + file]))
            (vendor / file).write_bytes(content)
        (vendor / "revision.txt").write_text(REV + "\n")
    if not central:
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
    cli.add_argument("--regbn", type=Path)
    cli.add_argument("--workspace", choices=("combined", "selective-correction", "regbn"),
                     default="combined")
    cli.add_argument("--central", action="store_true",
                     help="Render launchers for execution/<workspace>/ and results/<workspace>/")
    args = cli.parse_args()
    prepare(args.destination, args.regbn, args.workspace, central=args.central)
