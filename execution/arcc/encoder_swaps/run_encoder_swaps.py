"""Run a declared swap workload from a verified, separately prepared workspace.

--verify-only reads the package inventory without starting a kernel. Scientific
cells come from the maintained notebook; only execution settings are injected.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import sys
import uuid

from nbconvert.preprocessors import ExecutePreprocessor

WORKSPACE = Path(__file__).resolve().parent
BENCHMARKS = ("cov_vac_degradation", "fungal_expression", "ecoli_proteins", "mrna_stability")
NOTEBOOK = "Code/stage4/encoder_swaps.ipynb"
ECOLI_EXPERIMENTS = ("ecoli_ernie", "ecoli_nucleicbert")
RNA_SWAP_EXPERIMENT = "rna_encoder_swaps"
RNA_SWAP_BENCHMARKS = ("cov_vac_degradation", "fungal_expression", "mrna_stability")
RNA_SWAP_ENCODERS = ("rnaernie", "ernierna", "nucleicbert")
RNA_EXPERIMENTS = (*ECOLI_EXPERIMENTS, RNA_SWAP_EXPERIMENT)
EXPERIMENTS = ("full", *RNA_EXPERIMENTS)
NUCLEICBERT_FIT_VARIANTS = {"gated": ("mil",), "remaining": ("concat", "unimodal:rna")}
RNA_SWAP_FIT_VARIANTS = ("mil", "concat", "unimodal:rna")


class LiveOutputPreprocessor(ExecutePreprocessor):
    """Forward text immediately while preserving nbconvert's saved outputs."""

    def process_message(self, msg, cell, cell_index):
        output = super().process_message(msg, cell, cell_index)
        if msg["msg_type"] == "stream":
            content = msg["content"]
            stream = sys.stderr if content["name"] == "stderr" else sys.stdout
            stream.write(content["text"])
            stream.flush()
        return output


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def package_path(root, relative):
    """Manifest names use portable relative paths, never external file references."""
    if not isinstance(relative, str) or "\\" in relative or ":" in relative:
        raise ValueError(f"Invalid package path: {relative!r}")
    name = PurePosixPath(relative)
    if name.is_absolute() or ".." in name.parts or not name.parts:
        raise ValueError(f"Invalid package path: {relative!r}")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Package path escapes workspace: {relative}")
    return path


def verify_preserved_inputs(workspace=None):
    """Verify copied code and preserved inputs; never repair or update a snapshot."""
    root = Path(workspace or WORKSPACE).resolve()
    snapshot = json.loads((root / "source-snapshot.json").read_text(encoding="utf-8"))
    if snapshot.get("schema_version") != 2:
        raise ValueError("Use a newly prepared v2 workspace; preserve older ARCC snapshots unchanged.")
    entries = snapshot.get("files")
    if not isinstance(entries, list) or not entries:
        raise ValueError("The package has no file inventory.")
    checked = {}
    for entry in entries:
        relative = entry["destination"]
        if relative in checked:
            raise ValueError(f"Duplicate inventory entry: {relative}")
        path = package_path(root, relative)
        if not path.is_file():
            raise FileNotFoundError(f"Missing prepared file: {relative}")
        actual = sha256(path)
        if actual != entry["initial_copy_sha256"]:
            raise ValueError(f"Prepared file changed: {relative}; prepare a new snapshot.")
        checked[relative] = actual
    required = {NOTEBOOK, "run_encoder_swaps.py", "Code/shared_code/fusion/swap_plan.py",
                "Code/shared_code/fusion/result_sets.py"}
    if not required <= checked.keys():
        raise ValueError(f"Missing execution inventory: {sorted(required - checked.keys())}")
    if not any(p.startswith("datasets/") for p in checked):
        raise ValueError("No preserved dataset inputs in the inventory.")
    if not any(p.startswith("historical_results/Code/") for p in checked):
        raise ValueError("No fixed historical selection inputs in the inventory.")
    return snapshot, checked


def overlaps(first, second):
    first, second = Path(first).resolve(), Path(second).resolve()
    return first.is_relative_to(second) or second.is_relative_to(first)


def newton_outputs(workspace):
    if "ARCC_LAYOUT_ROOT" in os.environ:
        from newton_layout import workspace_path
        return workspace_path(Path(workspace).resolve(), "outputs")
    return Path(workspace) / "outputs"


def validate_destinations(workspace, output_root, cache_root, files, purpose):
    """Keep results in their assigned directory and away from copied inputs and caches."""
    workspace, output_root = Path(workspace).resolve(), Path(output_root).resolve()
    if purpose == "newton" and "ARCC_LAYOUT_ROOT" in os.environ:
        if not output_root.is_relative_to(newton_outputs(workspace)):
            raise ValueError("Output root must stay in this experiment's results directory.")
    elif output_root == workspace or not output_root.is_relative_to(workspace):
        raise ValueError("Output root must be a separate directory inside the prepared workspace.")
    if overlaps(output_root, cache_root):
        raise ValueError("Outputs and embedding caches must not overlap.")
    protected = ("Code", "datasets", "historical_results", "evidence")
    if any(overlaps(output_root, workspace / p) for p in protected):
        raise ValueError("Outputs overlap a protected input/source directory.")
    if any(overlaps(output_root, package_path(workspace, p)) for p in files):
        raise ValueError("Outputs overlap a prepared file.")
    if purpose == "local_pilot" and overlaps(output_root, workspace / "outputs"):
        raise ValueError("Local pilots must use a separate destination, such as pilot_outputs.")
    if purpose == "newton" and overlaps(output_root, workspace / "pilot_outputs"):
        raise ValueError("Newton results must stay separate from local pilot outputs.")


def validate_extension(workspace, output_root, cache_root, new_cache_root, files, *, rna_singles=False):
    """An extension may write new RNA caches, never the previously used cache tree."""
    workspace = Path(workspace).resolve()
    output_root, new_cache_root = Path(output_root).resolve(), Path(new_cache_root).resolve()
    if "ARCC_LAYOUT_ROOT" in os.environ and output_root.is_relative_to(newton_outputs(workspace)):
        from newton_layout import paths
        if new_cache_root != paths(workspace)["ARCC_NEW_CACHE_ROOT"]:
            raise ValueError("Use this extension's separate embedding directory.")
    elif not new_cache_root.is_relative_to(workspace) or new_cache_root == workspace:
        raise ValueError("New RNA caches must live inside the separate prepared workspace.")
    if any(overlaps(new_cache_root, root) for root in (output_root, cache_root)):
        raise ValueError("New RNA caches must be separate from outputs and existing caches.")
    if any(overlaps(new_cache_root, workspace / name)
           for name in ("Code", "datasets", "historical_results", "evidence")):
        raise ValueError("New RNA caches overlap a protected source directory.")
    if any(overlaps(new_cache_root, package_path(workspace, name)) for name in files):
        raise ValueError("New RNA caches overlap a prepared file.")
    if output_root in {newton_outputs(workspace), workspace / "pilot_outputs"}:
        raise ValueError("An RNA extension needs its own output subdirectory.")
    if rna_singles and any(overlaps(output_root, parent / "ecoli_ernie")
                           for parent in (newton_outputs(workspace), workspace / "pilot_outputs")):
        raise ValueError("RNA-only fits require a destination separate from existing fusion results.")


def acquire_locks(stack, directory, benchmarks, seeds):
    """OS locks release after failure; duplicate cooperative writers fail promptly."""
    directory.mkdir(parents=True, exist_ok=True)
    for benchmark in sorted(benchmarks):
        for seed in sorted(seeds):
            handle = stack.enter_context((directory / f"{benchmark}-seed{seed}.lock").open("a+b"))
            try:
                if os.name == "nt":
                    import msvcrt
                    if handle.seek(0, 2) == 0:
                        handle.write(b"\0")
                        handle.flush()
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(f"Another writer holds {benchmark}, seed {seed}.") from error


def save_record(path, record):
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(record, indent=2) + "\n")
    os.replace(temporary, path)


def verify_rinalmo_reference(reference_root, benchmark, rows, old_caches, verification):
    """Bind the extension to the original RiNALMo cohort and both unchanged caches."""
    from shared_code.fusion import run_identity

    if set(old_caches) != {"dna", "prot"}:
        raise ValueError("RNA Encoder Swaps requires the original DNA and protein caches.")
    reference = (Path(reference_root) / "outputs/phaseB" / benchmark / "rinalmo" /
                 f"{benchmark}__concat__lambda0.0__ch100__equation__seed0.json")
    saved = json.loads(reference.read_text(encoding="utf-8"))
    recorded = run_identity.recorded_blf_inputs(saved)
    if (saved["benchmark"], saved["variant"], saved["config"]["seed"], recorded["encoders"]) != (
            benchmark, "concat", 0, {"dna": "ntv2_100m", "rna": "rinalmo", "prot": "esm2_8m"}):
        raise ValueError(f"{benchmark}: unexpected reference benchmark, model or encoder mapping.")
    caches = saved["identity"]["inputs"]["caches"]
    for modality, directory in old_caches.items():
        actual = run_identity.cache_record(directory, verification=verification)
        if actual != caches[modality]:
            raise ValueError(f"{benchmark}: {modality} cache differs from the saved RiNALMo reference.")
    expected = run_identity.blf_identity(
        rows=rows, benchmark=benchmark, variant="concat", config=saved["config"],
        encoders=recorded["encoders"], caches=caches, task="regression",
    )
    if expected != saved["identity"]:
        raise ValueError(f"{benchmark}: rows, targets, partitions or recipe differ from the reference.")
    return sha256(reference)


def verify_rna_swap_tokenizer(encoder, texts):
    """Refuse inputs that alter positional correspondence before loading weights."""
    from shared_code.encoders import load_tokenizer
    from shared_code.fusion.token_embeddings import structural_token_ids

    tokenizer = load_tokenizer(encoder)
    framing = structural_token_ids(tokenizer)
    limit = min(encoder.max_len, getattr(tokenizer, "model_max_length", encoder.max_len))
    for text in dict.fromkeys(texts):
        ids = tokenizer(text)["input_ids"]
        if (len(ids) > limit
                or sum(token not in framing for token in ids) != len(text)
                or getattr(tokenizer, "unk_token_id", None) in ids):
            raise ValueError(f"{encoder.key}: an input of length {len(text)} does not preserve all bases.")


class NotebookExecution:
    """Execution paths and producer checks; no scientific model configuration."""

    def __init__(self, config):
        self.config = config
        self.root = Path(config["workspace"]).resolve()
        self.output = Path(config["output_root"]).resolve()
        self.snapshot, self.files = verify_preserved_inputs(self.root)
        validate_destinations(self.root, self.output, config["cache_root"],
                              self.files, config["purpose"])
        self.experiment = config.get("experiment", "full")
        if self.experiment != self.snapshot.get("experiment", "full"):
            raise ValueError("Requested experiment differs from the prepared snapshot.")
        self.rna_singles = config.get("rna_singles", False)
        if self.rna_singles and (self.experiment != "ecoli_ernie" or config["mode"] != "train"):
            raise ValueError("RNA-only follow-up requires E. coli extension training.")
        if self.experiment in ECOLI_EXPERIMENTS:
            if config["benchmarks"] != ["ecoli_proteins"]:
                raise ValueError("The E. coli extension cannot run another benchmark.")
        if self.experiment == RNA_SWAP_EXPERIMENT:
            if (len(config["benchmarks"]) != 1 or config["benchmarks"][0] not in RNA_SWAP_BENCHMARKS
                    or config.get("rna_encoder") not in RNA_SWAP_ENCODERS):
                raise ValueError("Choose one benchmark from the three-benchmark panel and RNA encoder.")
        if self.experiment in RNA_EXPERIMENTS:
            validate_extension(self.root, self.output, config["cache_root"],
                               config["new_cache_root"], self.files, rna_singles=self.rna_singles)
            if any(overlaps(config["reference_root"], path)
                   for path in (self.root, self.output, config["new_cache_root"])):
                raise ValueError("The completed reference workspace must remain separate and read-only.")
        self.snapshot_sha = sha256(self.root / "source-snapshot.json")
        self.device = config["device"]

    def observe_kernel(self, torch):
        """Check the executing kernel, not merely the submission shell's request."""
        if self.config["mode"] in {"train", "extract"}:
            if self.config["purpose"] == "newton" and not os.environ.get("SLURM_JOB_ID"):
                raise RuntimeError("Newton training requires an allocated Slurm job.")
            if self.device == "cuda":
                if not torch.cuda.is_available():
                    raise RuntimeError("CUDA unavailable; refusing CPU fallback.")
                actual = torch.cuda.get_device_name(0)
                expected = self.config["expected_gpu"]
                if not expected or expected.casefold() not in actual.casefold():
                    raise RuntimeError(f"Observed GPU {actual!r} does not match {expected!r}.")
            elif self.config["purpose"] == "newton":
                raise RuntimeError("Newton production fits require CUDA.")
        import importlib.metadata as metadata
        packages = {}
        for name in ("numpy", "pandas", "scipy", "scikit-learn", "torch", "nbconvert", "nbclient"):
            try:
                packages[name] = metadata.version(name)
            except metadata.PackageNotFoundError:
                packages[name] = None
        self.environment = {
            "host": platform.node(), "python": sys.version, "platform": platform.platform(),
            "device": self.device, "gpu": torch.cuda.get_device_name(0) if self.device == "cuda" else None,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "packages": packages,
        }
        launch = Path(self.config["launch_record"])
        record = json.loads(launch.read_text(encoding="utf-8"))
        record["kernel_environment"] = self.environment
        save_record(launch, record)
        print("Kernel environment:", json.dumps(self.environment), flush=True)

    def result_paths(self):
        from shared_code.fusion.result_sets import SwapResultSet, historical_originals
        historical = self.root / "historical_results/Code"
        analysis = self.output / "phaseB/analyses/paired-report-v1"
        return SwapResultSet(
            name=self.config["purpose"], root=self.root,
            originals={key: [self.output / "phaseA" / key] for key in BENCHMARKS},
            swaps=self.output / "phaseB", selection_originals=historical_originals(historical),
            selection_swaps=historical / "stage4/results/phaseB",
            saved_report_dirs=(analysis,), analysis_dir=analysis,
            fixed_historical_selection=True, imported=False,
        )

    def require_producer(self, record):
        if not isinstance(record, dict) or not isinstance(record.get("producer"), dict):
            raise ValueError("Result/checkpoint has no producer record.")
        context = record["producer"].get("arcc_execution")
        if not isinstance(context, dict):
            raise ValueError("Result/checkpoint has no execution cohort record.")
        expected = {"source_snapshot_sha256": self.snapshot_sha, "purpose": self.config["purpose"],
                    "output_root": str(self.output)}
        if any(context.get(key) != value for key, value in expected.items()):
            raise ValueError("Result/checkpoint belongs to another execution cohort; preserve it.")
        if context.get("experiment", "full") != self.experiment:
            raise ValueError("Result/checkpoint belongs to another experiment.")
        if context.get("rna_singles", False) != self.rna_singles:
            raise ValueError("Result/checkpoint belongs to another fit panel.")
        if not context.get("launch_record") or not context.get("selection_source_sha256"):
            raise ValueError("Result/checkpoint lacks launch or fixed-selection evidence.")
        if context.get("selection_seed") != 0:
            raise ValueError("The historical selection seed must remain zero.")
        sources = context["selection_source_sha256"]
        if not isinstance(sources, dict) or any(
            not isinstance(name, str) or not name.startswith("historical_results/Code/")
            or self.files.get(name) != digest
            for name, digest in sources.items()
        ):
            raise ValueError("Historical selection hashes do not match the prepared inputs.")
        try:
            if any(sha256(package_path(self.root, name)) != digest for name, digest in sources.items()):
                raise ValueError("Historical selection evidence changed after package verification.")
        except OSError as error:
            raise ValueError("Historical selection evidence is no longer readable.") from error
        name = context["launch_record"]
        if not isinstance(name, str) or Path(name).name != name or "/" in name or "\\" in name:
            raise ValueError("Launch evidence must name a file inside this output's logs.")
        try:
            launch = json.loads((self.output / "logs" / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError("Referenced launch evidence is missing or invalid.") from error
        if not isinstance(launch, dict):
            raise ValueError("Referenced launch evidence must be an object.")
        settings = launch.get("configuration", {})
        if not isinstance(settings, dict):
            raise ValueError("Referenced launch has no configuration.")
        if (launch.get("snapshot_sha256") != self.snapshot_sha
                or settings.get("purpose") != self.config["purpose"]
                or settings.get("output_root") != str(self.output)
                or settings.get("workspace") != str(self.root)
                or settings.get("experiment", "full") != self.experiment
                or settings.get("rna_singles", False) != self.rna_singles
                or settings.get("mode") != "train"
                or launch.get("status") not in {"running", "completed", "failed_or_interrupted"}):
            raise ValueError("Launch evidence does not describe this training cohort.")
        if self.experiment == "ecoli_nucleicbert":
            variants = NUCLEICBERT_FIT_VARIANTS.get(settings.get("nucleicbert_stage"))
            variant = record.get("variant")
            if variants is None or (variant is not None and variant not in variants):
                raise ValueError("Launch evidence does not cover this NucleicBERT fit variant.")
        if self.experiment == RNA_SWAP_EXPERIMENT and (
                settings.get("rna_encoder") != self.config["rna_encoder"]
                or record.get("variant") not in (None, *RNA_SWAP_FIT_VARIANTS)
                or not context.get("rinalmo_reference_sha256")
                or context["rinalmo_reference_sha256"] != launch.get("rinalmo_reference_sha256")):
            raise ValueError("Launch evidence does not cover this RNA encoder or fit variant.")
        environment = context.get("kernel_environment")
        if not isinstance(environment, dict) or environment != launch.get("kernel_environment"):
            raise ValueError("Observed kernel environment is missing or differs from its launch.")
        if self.config["purpose"] == "newton":
            gpu = environment.get("gpu")
            expected_gpu = settings.get("expected_gpu")
            if (environment.get("device") != "cuda" or not isinstance(gpu, str)
                    or not isinstance(expected_gpu, str) or not expected_gpu
                    or expected_gpu.casefold() not in gpu.casefold()):
                raise ValueError("Newton fit lacks matching observed CUDA/GPU evidence.")
            if (self.config["mode"] == "train" and self.config["expected_gpu"].casefold()
                    not in gpu.casefold()):
                raise ValueError("Completed fit used a different GPU from the requested cohort.")
        if record.get("benchmark") is not None and record["benchmark"] not in settings.get("benchmarks", []):
            raise ValueError("Fit benchmark differs from its launch.")
        seed = record.get("config", {}).get("seed")
        if seed is not None and seed != settings.get("seed"):
            raise ValueError("Fit seed differs from its launch.")

    def check_results(self):
        for key in self.config["benchmarks"]:
            paths = list((self.output / "phaseA" / key).glob("*.json"))
            paths += list((self.output / "phaseB" / key).glob("*/*.json"))
            for path in paths:
                if self.experiment == RNA_SWAP_EXPERIMENT and path.parent.name != self.config["rna_encoder"]:
                    continue
                try:
                    self.require_producer(json.loads(path.read_text(encoding="utf-8")))
                except (ValueError, TypeError, AttributeError) as error:
                    raise ValueError(f"Unsupported existing result {path}: {error}") from error

    def checkpoint_preflight(self, path, requested):
        import torch
        from shared_code.fusion import train
        # These are trusted local recovery files; torch.load is not an untrusted-file reader.
        payload = torch.load(path, map_location="cpu", weights_only=False)
        self.require_producer(payload)
        del payload
        train.checkpoint_preflight(path, requested)

    def check_rna_swap_inputs(self, benchmark, rows, old_caches, verification):
        """Check the exact comparison cohort before extraction or fitting."""
        from shared_code.encoders import ENCODERS
        from shared_code.fusion.token_embeddings import inputs_for_rows

        if self.config["mode"] == "extract":
            encoder = ENCODERS[self.config["rna_encoder"]]
            verify_rna_swap_tokenizer(encoder, inputs_for_rows(encoder, rows["sequence"].tolist()))
        self.rinalmo_reference_sha256 = verify_rinalmo_reference(
            self.config["reference_root"], benchmark, rows, old_caches, verification)
        launch = Path(self.config["launch_record"])
        record = json.loads(launch.read_text(encoding="utf-8"))
        record["rinalmo_reference_sha256"] = self.rinalmo_reference_sha256
        save_record(launch, record)

    def producer(self, plan):
        from shared_code.fusion import run_identity
        producer = run_identity.producer_record(device=self.device, repository=self.root)
        producer["arcc_execution"] = {
            "purpose": self.config["purpose"], "output_root": str(self.output),
            "experiment": self.experiment,
            "launch_record": Path(self.config["launch_record"]).name,
            "source_snapshot_sha256": self.snapshot_sha, "selection_seed": 0,
            "selected_single_variants": plan.selected_singles,
            "selection_source_sha256": {
                Path(path).relative_to(self.root).as_posix(): sha256(path)
                for path in plan.selection_sources
            },
            "kernel_environment": self.environment,
        }
        if self.rna_singles:
            producer["arcc_execution"]["rna_singles"] = True
        if self.experiment == RNA_SWAP_EXPERIMENT:
            producer["arcc_execution"]["rinalmo_reference_sha256"] = self.rinalmo_reference_sha256
        return producer


def _code_cell_index(notebook, cell_id):
    matches = [index for index, cell in enumerate(notebook.cells) if cell.get("id") == cell_id]
    if len(matches) != 1 or notebook.cells[matches[0]].cell_type != "code":
        raise ValueError(f"Expected one maintained {cell_id} code cell.")
    return matches[0]


def prepare_notebook(notebook, config):
    """Inject overrides after all settings, supporting old notebook snapshots."""
    import copy
    import nbformat
    notebook = copy.deepcopy(notebook)
    split_settings = any(cell.get("id") == "swaps-run-mode" for cell in notebook.cells)
    settings_ids = (("swaps-run-mode", "swaps-settings", "swaps-locations")
                    if split_settings else ("swaps-settings",))
    settings_indices = [_code_cell_index(notebook, cell_id) for cell_id in settings_ids]
    if settings_indices != sorted(settings_indices):
        raise ValueError("Expected settings order: " + ", ".join(settings_ids))
    # Snapshot/producer identities retain 'full'; only the new notebook uses this label.
    notebook_experiment = config.get("experiment", "full")
    if split_settings and notebook_experiment == "full":
        notebook_experiment = "encoder_swaps"
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    focused_settings = []
    if notebook_experiment == "ecoli_nucleicbert":
        stage = config.get("nucleicbert_stage")
        # Extraction plans one gated fit to discover its cache dependencies only.
        variants = NUCLEICBERT_FIT_VARIANTS[stage or "gated"]
        focused_settings = [
            "SWAPS = [('rna', 'nucleicbert')]",
            f"FOCUSED_FIT_VARIANTS = {variants!r}",
        ]
    if notebook_experiment == RNA_SWAP_EXPERIMENT:
        focused_settings = [
            f"SWAPS = [('rna', {config['rna_encoder']!r})]",
            f"FOCUSED_FIT_VARIANTS = {RNA_SWAP_FIT_VARIANTS!r}",
        ]
    if notebook_experiment == "ecoli_nucleicbert" or (
            notebook_experiment == RNA_SWAP_EXPERIMENT and config["rna_encoder"] == "nucleicbert"):
        storage_cell = notebook.cells[_code_cell_index(notebook, "swaps-storage-estimate")]
        storage_cell.source += (
            "\n\n# Supply the released checkpoint's feature width for the disk estimate.\n"
            "from shared_code.nucleicbert import HIDDEN_SIZE as NUCLEICBERT_WIDTH\n"
            "WIDTHS['nucleicbert'] = NUCLEICBERT_WIDTH"
        )
    source = "\n".join([
        "# Launcher-supplied execution boundary; scientific settings remain above.",
        "import sys", "from pathlib import Path",
        f"_execution_config = {config!r}",
        "sys.path.insert(0, _execution_config['workspace'])",
        "from run_encoder_swaps import NotebookExecution",
        "EXECUTION = NotebookExecution(_execution_config)",
        "EXECUTION.observe_kernel(torch)", "EXECUTION.check_results()",
        f"EXPERIMENT = {notebook_experiment!r}",
        "READ_SAVED_RESULTS = _execution_config['mode'] not in ('train', 'extract')",
        "RUN_TRAINING = _execution_config['mode'] == 'train'",
        "RUN_ERNIE_RNA_SINGLES = _execution_config.get('rna_singles', False)",
        "RUN_SAVED_COMPARISONS = _execution_config['mode'] == 'report'",
        "RUN_ECOLI_MRNAFM_COMPARISON = False",
        # Older packaged notebooks use RUN_BOOTSTRAP for the interval switch.
        "RUN_BOOTSTRAP = RUN_SINGLE_SEED_INTERVALS = False", "CACHE_REUSE_ONLY = True",
        "if _execution_config['mode'] == 'extract': CACHE_REUSE_ONLY = False",
        "SEED = _execution_config['seed']", "BENCHMARKS = tuple(_execution_config['benchmarks'])",
        "DEVICE = EXECUTION.device", "CACHE_ROOT = Path(_execution_config['cache_root'])",
        f"NEW_CACHE_ROOT = (Path(_execution_config['new_cache_root']) if EXPERIMENT in {RNA_EXPERIMENTS!r} else None)",
        "if EXPERIMENT == 'ecoli_ernie':",
        "    SWAPS = [('rna', 'rnaernie'), ('rna', 'ernierna')]",
        "    STABILITY_SWAPS = []",
        *focused_settings,
        f"if EXPERIMENT in {RNA_EXPERIMENTS!r}:",
        "    REFERENCE_SWAP_ROOT = Path(_execution_config['reference_root']) / 'outputs/phaseB'",
        "RESULT_PATHS = EXECUTION.result_paths()", "RESULTS_ROOT = RESULT_PATHS.swaps",
        "ORIGINAL_RESULTS = RESULT_PATHS.originals", "COMPARISON_DIR = RESULT_PATHS.analysis_dir",
        "CHECKPOINT_VALIDATOR = EXECUTION.checkpoint_preflight",
        "FIT_PRODUCER = lambda benchmark: EXECUTION.producer(FIT_PLANS[benchmark])",
        "print('Execution:', _execution_config['purpose'], BENCHMARKS, 'seed', SEED, 'outputs:', EXECUTION.output)",
    ])
    notebook.cells.insert(settings_indices[-1] + 1,
                          nbformat.v4.new_code_cell(source, id="execution-settings"))
    return notebook


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--mode", choices=("train", "report", "extract"))
    parser.add_argument("--rna-singles", action="store_true",
                        help="Fit only the two E. coli RNA-only baselines using the existing RNA caches")
    parser.add_argument("--rna-encoder", choices=RNA_SWAP_ENCODERS,
                        help="Choose one RNA replacement for the three-benchmark RNA encoder swap panel")
    parser.add_argument("--nucleicbert-stage", choices=tuple(NUCLEICBERT_FIT_VARIANTS),
                        help="Fit MIL first, then concatenation and RNA-only in the remaining stage")
    parser.add_argument("--experiment", choices=EXPERIMENTS,
                        help="Must match the separately prepared snapshot; defaults to its experiment")
    parser.add_argument("--benchmark", choices=(*BENCHMARKS, "all"))
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--kernel")
    parser.add_argument("--purpose", choices=("newton", "local_pilot"), default="newton")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--new-cache-root", type=Path,
                        help="New RNA caches inside the extension workspace; existing caches stay read-only")
    parser.add_argument("--reference-root", type=Path,
                        help="Completed Newton swap workspace, read-only reference for the extension")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--expected-gpu", default=os.environ.get("ARCC_EXPECTED_GPU", ""))
    args = parser.parse_args(argv)
    snapshot, files = verify_preserved_inputs()
    if args.verify_only:
        print(f"Verified {len(files)} files against the prepared source snapshot.")
        return
    experiment = args.experiment or snapshot.get("experiment", "full")
    if experiment not in EXPERIMENTS or experiment != snapshot.get("experiment", "full"):
        parser.error("Experiment must match the prepared snapshot.")
    focused = experiment in RNA_EXPERIMENTS
    if experiment in ECOLI_EXPERIMENTS and args.benchmark is None:
        args.benchmark = "ecoli_proteins"
    if experiment in ECOLI_EXPERIMENTS and args.benchmark != "ecoli_proteins":
        parser.error("The E. coli extension only supports ecoli_proteins.")
    if experiment == RNA_SWAP_EXPERIMENT:
        if args.benchmark not in RNA_SWAP_BENCHMARKS or args.rna_encoder is None:
            parser.error("RNA Encoder Swaps requires one declared benchmark and --rna-encoder.")
    elif args.rna_encoder is not None:
        parser.error("--rna-encoder is only for the three-benchmark RNA encoder swap panel.")
    if args.rna_singles and (experiment != "ecoli_ernie" or args.mode != "train" or args.seed is None):
        parser.error("--rna-singles requires the E. coli extension, training mode and an explicit seed.")
    if args.nucleicbert_stage and (experiment != "ecoli_nucleicbert" or args.mode != "train"):
        parser.error("--nucleicbert-stage is only for NucleicBERT training.")
    if experiment == "ecoli_nucleicbert" and args.mode == "train" and not args.nucleicbert_stage:
        parser.error("Choose --nucleicbert-stage gated or remaining for NucleicBERT training.")
    if focused and args.mode == "report":
        parser.error("The extension has no selected-single/three-seed report; read its saved fit table.")
    if args.mode == "extract" and not focused:
        parser.error("Extraction is limited to a separately prepared RNA extension.")
    if args.mode == "extract" and args.seed is not None:
        parser.error("RNA extraction is shared across training seeds; omit --seed.")
    if experiment == "ecoli_ernie" and args.mode == "train" and args.seed is None:
        args.seed = 0
    central = "ARCC_LAYOUT_ROOT" in os.environ and args.purpose == "newton"
    if args.cache_root is None:
        args.cache_root = Path(os.environ["ARCC_CACHE_ROOT"]) if central else WORKSPACE / "Code/stage3/embeddings"
    if central and focused and args.reference_root is None:
        args.reference_root = Path(os.environ["ARCC_REFERENCE_ROOT"])
    if focused and args.reference_root is None:
        parser.error("The extension requires --reference-root for completed Newton comparison evidence.")
    if not args.mode or not args.benchmark or not args.kernel:
        parser.error("Execution requires --mode, --benchmark and --kernel.")
    if args.mode in {"train", "extract"}:
        if args.benchmark == "all" or (args.mode == "train" and args.seed is None):
            parser.error("Train one explicit benchmark and seed per invocation.")
        if args.purpose == "newton" and not os.environ.get("SLURM_JOB_ID"):
            parser.error("Newton training requires an allocated Slurm job.")
        if args.purpose == "local_pilot" and args.device is None:
            parser.error("A local pilot requires an explicit --device and separate output destination.")
        device = args.device or "cuda"
        if args.purpose == "newton" and device != "cuda":
            parser.error("Newton production fits require CUDA.")
        if device == "cuda" and not args.expected_gpu.strip():
            parser.error("Supply --expected-gpu from an observed preflight.")
    else:
        if args.seed is not None or args.device == "cuda":
            parser.error("Reporting uses CPU and all three seeds; omit --seed and --device cuda.")
        device = "cpu"
    default_output = newton_outputs(WORKSPACE) if args.purpose == "newton" else WORKSPACE / "pilot_outputs"
    if focused:
        default_output /= "ecoli_ernie_singles" if args.rna_singles else experiment
    output = (args.output_root or default_output).expanduser().resolve()
    cache = args.cache_root.expanduser().resolve()
    validate_destinations(WORKSPACE, output, cache, files, args.purpose)
    default_cache = WORKSPACE / "extension_embeddings"
    if args.purpose == "newton" and "ARCC_LAYOUT_ROOT" in os.environ:
        default_cache = Path(os.environ["ARCC_NEW_CACHE_ROOT"])
    new_cache = (args.new_cache_root or default_cache).expanduser().resolve()
    if focused:
        validate_extension(WORKSPACE, output, cache, new_cache, files, rna_singles=args.rna_singles)
        reference = args.reference_root.expanduser().resolve()
        if not (reference / "outputs/phaseB" / args.benchmark / "rinalmo").is_dir():
            parser.error("--reference-root lacks the completed Newton RiNALMo benchmark directory.")
        if overlaps(reference, WORKSPACE):
            parser.error("Use a separate extension workspace; preserve the completed Newton reference workspace.")
    elif args.new_cache_root is not None:
        parser.error("--new-cache-root belongs only to a separately prepared RNA extension.")
    else:
        reference = None
    benchmarks = BENCHMARKS if args.benchmark == "all" else (args.benchmark,)
    config = {"workspace": str(WORKSPACE), "output_root": str(output), "cache_root": str(cache),
              "mode": args.mode, "purpose": args.purpose, "device": device,
              "experiment": experiment, "rna_singles": args.rna_singles,
              "new_cache_root": str(new_cache) if focused else None,
              "reference_root": str(reference) if reference is not None else None,
              "benchmarks": list(benchmarks), "seed": args.seed or 0, "expected_gpu": args.expected_gpu}
    if experiment == "ecoli_nucleicbert":
        config["nucleicbert_stage"] = args.nucleicbert_stage
    if experiment == RNA_SWAP_EXPERIMENT:
        config["rna_encoder"] = args.rna_encoder
    import nbformat
    with ExitStack() as stack:
        seeds = (args.seed,) if args.mode == "train" else (0, 1, 2)
        lock_suffix = args.rna_encoder or ""
        acquire_locks(stack, output / ".locks" / lock_suffix, benchmarks, seeds)
        if args.mode == "extract":
            acquire_locks(stack, new_cache / ".locks" / lock_suffix, benchmarks, (0,))
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        label = args.benchmark if args.rna_encoder is None else f"{args.benchmark}-{args.rna_encoder}"
        name = f"{args.mode}-{label}-seed{args.seed}-{stamp}-{uuid.uuid4().hex[:8]}"
        logs, notebooks = output / "logs", output / "notebooks"
        logs.mkdir(parents=True, exist_ok=True)
        notebooks.mkdir(parents=True, exist_ok=True)
        record_path, executed_path = logs / f"{name}.json", notebooks / f"{name}.ipynb"
        config["launch_record"] = str(record_path)
        record = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                  "configuration": config, "snapshot_sha256": sha256(WORKSPACE / "source-snapshot.json"),
                  "source_commit": snapshot.get("source_commit"), "execution_source_sha256": files,
                  "selection": ("fixed RNA-only controls, no selection across singles" if args.rna_singles else
                                "historical seed-0 MIL penalty only; new single baseline not selected"
                                if focused else "preserved historical seed-0 validation choices"),
                  "host": platform.node(), "launcher_python": sys.version,
                  "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                  "executed_notebook": str(executed_path.relative_to(WORKSPACE))}
        notebook = prepare_notebook(nbformat.read(WORKSPACE / NOTEBOOK, as_version=4), config)
        save_record(record_path, record)
        # Even explicit extraction uses staged pinned weights; no network fallback.
        for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                           "TOKENIZERS_PARALLELISM": "false"}.items():
            previous = os.environ.get(key)
            stack.callback(lambda k=key, p=previous: os.environ.pop(k, None) if p is None
                           else os.environ.__setitem__(k, p))
            os.environ[key] = value
        print(f"Starting {args.mode}: {benchmarks}, seed {args.seed}; {executed_path}", flush=True)
        error = None
        try:
            processor = LiveOutputPreprocessor(timeout=None, kernel_name=args.kernel,
                                                allow_errors=False, record_timing=True)
            processor.preprocess(notebook, {"metadata": {"path": str(WORKSPACE)}})
        except BaseException as caught:
            error = caught
            raise
        finally:
            failures = []
            try:
                nbformat.write(notebook, executed_path)
            except Exception as caught:
                failures.append(caught)
            try:
                # The kernel adds observed environment evidence to this same launch record.
                record = json.loads(record_path.read_text(encoding="utf-8"))
                record.update(status="failed_or_interrupted" if error else "completed",
                              ended_utc=datetime.now(timezone.utc).isoformat())
                if error:
                    record["error"] = f"{type(error).__name__}: {error}"
                save_record(record_path, record)
            except Exception as caught:
                failures.append(caught)
            if failures:
                if error is None:
                    raise RuntimeError("Could not save execution evidence") from failures[0]
                if hasattr(error, "add_note"):
                    error.add_note(f"Saving execution evidence also failed: {failures}")


if __name__ == "__main__":
    if (WORKSPACE / "newton_layout.py").is_file():
        from newton_layout import activate
        activate(WORKSPACE)
    main()
