"""Preview centralized Newton paths, or use them for one explicitly supplied command."""

from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import subprocess
import sys


def checked(path):
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Linked workspace path: {}".format(path))
    return path


# These profiles describe installed experiments. Standalone packages keep their
# local paths. A central package must be launched from its recorded directory.
SWAPS = ("encoder-swaps", "rna-encoder-swaps", "ecoli-rna-extension", "ecoli-nucleicbert")
MIGRATED = SWAPS + ("ernie-cross", "residual-feature-gates", "stream-projection-widths",
                    "coupled-mamba", "partner-tasks-rpi2241", "pair-tables", "grouped-stability",
                    "fusion-mechanisms", "fungal-gates", "selective-correction", "regbn")


def result_directory(name):
    return Path("results") / name / ("outputs" if name in SWAPS else "")


def batch_script(content, name):
    """Slurm resolves log directives before the shell can export any variables."""
    if name not in MIGRATED:
        raise ValueError("Unknown migrated workspace")
    text = content.decode("utf-8").replace("\r\n", "\n")
    # The two width submitters run on the login node before Slurm exists.
    if name == "stream-projection-widths" and "#SBATCH" not in text:
        anchor = 'export ARCC_PROJECT_ROOT="$(pwd -P)"'
        if text.count(anchor) != 1 or 'record="${ARCC_RESULTS_ROOT:-outputs}/' not in text:
            raise ValueError("Unexpected width submitter")
        return text.replace(anchor, 'layout=$(python3 -B newton_layout.py --shell ' + name +
                            ') || exit 2\neval "$layout"').encode("utf-8")
    logs = "../../" + result_directory(name).as_posix() + "/logs/"
    for option in ("output", "error"):
        prefix = "#SBATCH --" + option + "="
        if text.count(prefix + "outputs/logs/") != 1:
            raise ValueError("Unexpected Slurm " + option + " directive")
        text = text.replace(prefix + "outputs/logs/", prefix + logs)
    lines = text.splitlines(True)
    index = next(i for i, line in enumerate(lines) if line.startswith("set -"))
    lines.insert(index + 1, 'cd "${SLURM_SUBMIT_DIR:?Submit from execution/' + name + '}"\n'
                 'layout=$(python3 -B newton_layout.py --shell ' + name + ') || exit 2\n'
                 'eval "$layout"\n')
    return "".join(lines).encode("utf-8")


def _input(base, future, current):
    """Prefer the staged location only when it is unambiguous."""
    new, old = checked(base / future), checked(base / current)
    if new.exists() and old.exists():
        raise ValueError("Conflicting input locations: {} and {}".format(new, old))
    return old if old.exists() else new


def paths(workspace):
    """Derive sibling directories from the physical path, including on Lustre."""
    workspace = Path(workspace).resolve()
    if workspace.parent.name != "execution" or not workspace.is_dir():
        raise ValueError("Use a prepared directory under execution/<experiment>.")
    base = workspace.parent.parent
    marker = workspace / "workspace.txt"
    if marker.exists() and marker.read_text().strip() != workspace.name:
        raise ValueError("Workspace name differs from workspace.txt")
    results = base / result_directory(workspace.name)
    # The frozen reference manifest addresses outputs/phaseB under the swap root.
    if workspace.name not in SWAPS and (workspace / "run_encoder_swaps.py").is_file():
        results /= "outputs"
    pairs = base / "embeddings/molecular-pairs"
    # NPInter variants carry a different extraction schema from the main pair table.
    if (workspace / "run_pair_variants.py").is_file():
        pairs /= "variants"
    layout = {key: checked(base / name) for key, name in {
        "ARCC_LAYOUT_ROOT": ".",
        "ARCC_PROJECT_ROOT": workspace,
        "ARCC_RESULTS_ROOT": results,
        "ARCC_REFERENCE_ROOT": "results/encoder-swaps",
        "ARCC_CACHE_ROOT": "embeddings/coding-sequences",
        "ARCC_PAIR_CACHE_ROOT": pairs,
        "ARCC_REGION_CACHE_ROOT": "embeddings/full-transcripts",
        "ARCC_PAIR_DATA_ROOT": "datasets/molecular-pairs",
        "ARCC_DATA_ROOT": "datasets/coding-sequences",
        "ARCC_REGION_DATA_ROOT": "datasets/full-transcripts",
        "ARCC_MODEL_ROOT": "models/pretrained",
        "ARCC_NEW_CACHE_ROOT": Path("embeddings/extensions") / workspace.name,
    }.items()}
    name = workspace.name
    if name not in MIGRATED:
        return layout
    def use(key, old):
        layout[key] = _input(base, layout[key], old)

    if name != "partner-tasks-rpi2241":
        use("ARCC_CACHE_ROOT", "encoder-swaps/Code/stage3/embeddings")
    if name == "pair-tables":
        # RPI2241 can migrate independently. Do not redirect these tables
        # merely because the common molecular-pairs directory exists.
        for key, old in (("ARCC_PAIR_DATA_ROOT", "pair-tables-newton/inputs"),
                         ("ARCC_PAIR_CACHE_ROOT", "pair-tables-newton/inputs/pair_entities")):
            roots = {_input(base, layout[key] / table, old + "/" + table).parent
                     for table in ("kiba", "davis", "npinter-matched", "dapseq", "robin-rna", "robin-rna-signal")
                     if (layout[key] / table).exists() or (base / old / table).exists()}
            if len(roots) > 1:
                raise ValueError("Split pair-table roots for " + key)
            if roots:
                layout[key] = roots.pop()
    if name in ("partner-tasks-rpi2241", "selective-correction", "regbn"):
        pair = "partner-tasks-rpi2241-newton/inputs"
        # Other tables can migrate independently of RPI2241.
        for key, old in (("ARCC_PAIR_DATA_ROOT", pair), ("ARCC_PAIR_CACHE_ROOT", pair + "/pair_entities")):
            layout[key] = _input(base, layout[key] / "rpi2241", old + "/rpi2241").parent
    if name in ("fusion-mechanisms", "fungal-gates"):
        use("ARCC_DATA_ROOT", "execution/encoder-swaps/datasets")
        layout["ARCC_GROUPED_SPLIT"] = checked(base / "results/grouped-stability/study/split.json")
    if name in ("fusion-mechanisms", "selective-correction"):
        use("ARCC_REGION_DATA_ROOT", "fusion-mechanisms/inputs/mrnabench")
        use("ARCC_REGION_CACHE_ROOT", "fusion-mechanisms/token_caches")
    if name in SWAPS[1:]:
        extension = "ecoli-rna-extension/nucleicbert" if name == "ecoli-nucleicbert" else name
        use("ARCC_NEW_CACHE_ROOT", extension + "/extension_embeddings")
    use("ARCC_MODEL_ROOT", "model-cache")
    return layout


def activate(workspace):
    """Apply the same defaults to direct CLI calls and batch jobs."""
    workspace = Path(workspace).resolve()
    manifest = workspace / "source-snapshot.json"
    target = json.loads(manifest.read_text(encoding="utf-8")).get("newton_workspace") if manifest.is_file() else None
    if target and (workspace.name != target or workspace.parent.name != "execution"):
        raise ValueError("Expected execution/" + target)
    if workspace.parent.name != "execution" or workspace.name not in MIGRATED:
        return
    layout = paths(workspace)
    os.environ.pop("ARCC_OUTPUT_ROOT", None)
    os.environ.update({key: str(value) for key, value in layout.items()})



def workspace_path(root, name):
    """Keep source files local and preserve the logical names in input manifests."""
    parts = PurePosixPath(name)
    if parts.is_absolute() or not parts.parts or ".." in parts.parts or "\\" in name or ":" in name:
        raise ValueError(f"Invalid workspace path: {name}")
    if "ARCC_LAYOUT_ROOT" in os.environ and parts.parts[0] in ("outputs", "inputs"):
        layout = paths(root)
        if str(layout["ARCC_LAYOUT_ROOT"]) != os.environ["ARCC_LAYOUT_ROOT"]:
            raise ValueError("Central layout does not match this workspace")
        if parts.parts[0] == "outputs":
            return checked(layout["ARCC_RESULTS_ROOT"].joinpath(*parts.parts[1:]))
        if parts.parts[:2] == ("inputs", "pair_entities"):
            return checked(layout["ARCC_PAIR_CACHE_ROOT"].joinpath(*parts.parts[2:]))
        if parts.parts[:2] == ("inputs", "gtex_caches"):
            return checked(layout["ARCC_REGION_CACHE_ROOT"].joinpath("gtex", *parts.parts[2:]))
        return checked(layout["ARCC_PAIR_DATA_ROOT"].joinpath(*parts.parts[1:]))
    return checked(root.joinpath(*parts.parts))


@contextmanager
def output_lock(path, *, wait=False):
    """Coordinate cluster jobs that could write the same output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        try:
            if os.name == "nt":
                import msvcrt
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK if wait else msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, PermissionError) as error:
            raise RuntimeError(f"Another job is writing {path.name}; retry after it finishes.") from error
        yield


def main(argv):
    workspace = Path.cwd().resolve()
    if Path(__file__).resolve().parent != workspace:
        raise ValueError("Run the packaged newton_layout.py from its own workspace.")
    layout = paths(workspace)
    if argv[:1] == ["--shell"]:
        if argv[1:] != [workspace.name] or workspace.name not in MIGRATED:
            raise ValueError("Submit from the matching execution directory.")
        print("unset ARCC_OUTPUT_ROOT")
        for key, value in layout.items():
            print("export {}={}".format(key, shlex.quote(str(value))))
        return
    if not argv:
        print(json.dumps({key: str(value) for key, value in layout.items()}, indent=2))
        return
    if argv[0] != "--" or len(argv) < 2:
        raise ValueError("Use newton_layout.py [-- command ...]")
    if not any((workspace / name).is_file() for name in ("source-snapshot.json", "SHA256SUMS")):
        raise ValueError("Missing package snapshot or checksums.")
    logs = checked(layout["ARCC_RESULTS_ROOT"] / "logs")
    logs.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("ARCC_OUTPUT_ROOT", None)
    env.update({key: str(value) for key, value in layout.items()})
    env.update(SBATCH_OUTPUT=str(logs / "%x-%j.out"), SBATCH_ERROR=str(logs / "%x-%j.err"),
               HF_HOME=str(layout["ARCC_MODEL_ROOT"] / "huggingface"),
               HF_HUB_CACHE=str(layout["ARCC_MODEL_ROOT"] / "huggingface/hub"),
               TORCH_HOME=str(layout["ARCC_MODEL_ROOT"] / "torch"))
    return subprocess.call(argv[1:], env=env)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except (ValueError, OSError) as error:
        sys.exit(str(error))
