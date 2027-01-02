"""
Prepare a local upload folder for a Newton experiment.

Each recipe lists the files its experiment needs. By default this command prints
what the upload includes, which inputs to supply separately and how to check
them on Newton. Use --destination to create the folder or --update to compare
an existing folder with the recipe. Add --apply to write that update locally.
"""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import indent

from encoder_swaps import package_spec as encoder_swaps
from fusion_studies import package_spec as fusion_studies
from grouped_stability import package_spec as grouped_stability
from partner_tasks import package_spec as partner_tasks
from coupled_mamba import package_spec as coupled_mamba
from fusion_variants import package_spec as fusion_variants
from logit_correction import package_spec as logit_correction
from pair_tables import package_spec as pair_tables
from pair_variants import package_spec as pair_variants
from prediction_heads import package_spec as prediction_heads
from gtex_mamba import package_spec as gtex_mamba
from rinalmo_sizes import package_spec as rinalmo_sizes
from input_guidance import describe_inputs
from newton_layout import batch_script, result_directory
from package_update import create_central_package, update_package


RECIPES = {
    "encoder_swaps": encoder_swaps,
    "grouped_stability": grouped_stability,
    "fusion_studies": fusion_studies,
    "partner_tasks": partner_tasks,
    "coupled_mamba": coupled_mamba,
    "fusion_variants": fusion_variants,
    "logit_correction": logit_correction,
    "pair_tables": pair_tables,
    "pair_variants": pair_variants,
    "prediction_heads": prediction_heads,
    "gtex_mamba": gtex_mamba,
    "rinalmo_sizes": rinalmo_sizes,
}


WORKSPACES = {
    "stream-projection-widths": ("fusion_variants", "full"),
    "residual-feature-gates": ("fusion_variants", "full"),
    "encoder-swaps": ("encoder_swaps", "full"),
    "rna-encoder-swaps": ("encoder_swaps", "rna_encoder_swaps"),
    "ecoli-rna-extension": ("encoder_swaps", "ecoli_ernie"),
    "ecoli-nucleicbert": ("encoder_swaps", "ecoli_nucleicbert"),
    "fusion-mechanisms": ("fusion_studies", "full"),
    "fungal-gates": ("fusion_studies", "full"),
    "grouped-stability": ("grouped_stability", "full"),
    "coupled-mamba": ("coupled_mamba", "full"),
    "partner-tasks-rpi2241": ("partner_tasks", "full"),
    "pair-tables": ("pair_tables", "full"),
}


def central_plan(plan, workspace, generated):
    """Render only launcher files. Keep the template digest alongside the upload digest."""
    root = Path(plan["source_root"])
    files = [dict(item) for item in plan["files"]]
    if workspace == "residual-feature-gates":
        files = [f for f in files if f["destination"] not in
                 ("submit_projection_widths.sbatch", "submit_mamba_sweep.sbatch")]
        plan = dict(plan, fits_per_batch=1, selection="explicit --residual-gate, --benchmark and --seed")
        plan.pop("projection_widths")
        plan.pop("designs")
    fusion = WORKSPACES[workspace][0] == "fusion_studies"
    if workspace == "fungal-gates":
        files.append(dict(source="execution/arcc/fusion_studies/fungal_gates.sh",
                          destination="fungal_gates.sh"))
    for item in files:
        name = item["destination"]
        if ".sbatch" not in name and name != "fungal_gates.sh":
            continue
        template = root / item["source"]
        if template.is_symlink() or not template.resolve().is_relative_to(root):
            raise ValueError("Invalid launcher path")
        data = template.read_bytes()
        original = hashlib.sha256(data).hexdigest()
        if original != item.get("sha256" if fusion else "source_sha256", original):
            raise ValueError("Launcher changed during preparation")
        if workspace == "residual-feature-gates":
            data = data.replace(b"--job-name=fusion-variants", b"--job-name=residual-gates")
        payload = (batch_script(data, workspace) if ".sbatch" in name
                   else data.replace(b"\r\n", b"\n"))
        target = generated / item["source"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        item.update(template_sha256=original, source_origin="generated_launcher", bytes=len(payload))
        if fusion:
            item.update(sha256=digest)
        else:
            item.update(source_sha256=digest, initial_copy_sha256=digest)
    return dict(plan, files=files, newton_workspace=workspace, directories=[],
                total_bytes=sum(item["bytes"] for item in files))


# -------- Choose an experiment and a local folder action --------


def read_command_line_options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    recipes = parser.add_subparsers(dest="recipe", required=True)
    for name in RECIPES:
        recipe = recipes.add_parser(name)
        recipe.add_argument(
            "--source-root", type=Path, default=Path(__file__).resolve().parents[2],
            help="repository to read (defaults to this checkout)",
        )
        folder_action = recipe.add_mutually_exclusive_group()
        folder_action.add_argument(
            "--destination", type=Path, help="create a folder beside the repository",
        )
        folder_action.add_argument(
            "--update", type=Path, help="show what would change in a prepared folder",
        )
        recipe.add_argument("--apply", action="store_true", help="write the update to the local folder")
        recipe.add_argument("--json", action="store_true", help="print the report and full file list as JSON")

        if name in {recipe for recipe, _ in WORKSPACES.values()}:
            recipe.add_argument("--workspace", choices=[key for key, (r, _) in WORKSPACES.items() if r == name],
                                help="Newton execution directory name for a centralized upload")
        if name in {"encoder_swaps", "grouped_stability"}:
            recipe.add_argument(
                "--cache-root", type=Path,
                help="protect an embedding cache path on creation (updates keep the original path)",
            )
        if name == "encoder_swaps":
            recipe.add_argument("--experiment", choices=encoder_swaps.EXPERIMENTS, default="full")
            recipe.add_argument(
                "--selection-workspace", type=Path,
                help="read historical selection records from this workspace",
            )

    options = parser.parse_args(argv)
    if options.apply and options.update is None:
        parser.error("--apply requires --update FOLDER")
    return options


# -------- Preview, create or update the upload folder --------


def prepare(options):
    workspace = getattr(options, "workspace", None)
    if options.update:
        previous = json.loads((options.update.expanduser() / "source-snapshot.json").read_bytes())
        if not isinstance(previous, dict):
            raise ValueError("Invalid package manifest")
        workspace = workspace or previous.get("newton_workspace")
    experiment = getattr(options, "experiment", "full")
    if workspace and WORKSPACES.get(workspace) != (options.recipe, experiment):
        raise ValueError("Workspace and recipe/experiment do not match: " + str(workspace))
    if options.recipe == "encoder_swaps":
        plan = encoder_swaps.build_plan(
            options.source_root, options.selection_workspace, options.cache_root,
            experiment=experiment,
        )
    elif options.recipe == "grouped_stability":
        plan = grouped_stability.build_plan(options.source_root, options.cache_root)
    else:
        plan = RECIPES[options.recipe].inventory(options.source_root)

    with TemporaryDirectory() as temporary:
        generated = Path(temporary).resolve()
        if workspace:
            plan = central_plan(plan, workspace, generated)
        return publish(options, experiment, plan, generated)


def publish(options, experiment, plan, generated):
    # Every mode uses the same file list and instructions for checking external inputs.
    report = {
        "recipe": options.recipe,
        "mode": "inventory preview",
        "file_count": len(plan["files"]),
        "total_bytes": plan["total_bytes"],
        **describe_inputs(options.recipe, experiment),
    }
    if options.recipe == "encoder_swaps":
        report["experiment"] = experiment
    if "newton_workspace" in plan:
        target = plan["newton_workspace"]
        report["newton_workspace"] = target
        if target == "residual-feature-gates":
            report["packaged"] = ["Nine residual gates, masked concatenation, the shared trainer, "
                                  "four benchmark CSVs and one explicit-fit launcher. No embeddings or fits."]
        report["newton_needs"] = [
            f"From execution/{target}/ verify {result_directory(target).as_posix()}/logs/ under the project root.",
            "Use the paths printed by newton_layout.py. Preserve existing input and result directories.",
        ]
        report["verify"] = ["python3 -B newton_layout.py"] + [
            command for command in report["verify"] if "--verify-only" in command
        ]
        if target == "fungal-gates":
            report["newton_needs"].append("Set ARCC_SNAPSHOT_SHA256 to the local snapshot digest before fungal_gates.sh check.")
    if options.json:
        report["files"] = plan["files"]

    if options.destination is None and options.update is None:
        return report

    source_roots = {"maintained_repository": plan["source_root"], "generated_launcher": generated}
    if options.recipe == "encoder_swaps":
        source_roots["historical_selection_workspace"] = plan["historical_selection"]["workspace"]
    if options.destination is not None:
        folder = options.destination.expanduser()
        if "newton_workspace" in plan:
            if options.recipe != "fusion_studies":
                state = encoder_swaps.git_state(Path(plan["source_root"]))
                if any(plan.get(key) != value for key, value in state.items()):
                    raise ValueError("Source state changed during package preparation.")
            create_central_package(options.recipe, plan, folder, source_roots)
        else:
            RECIPES[options.recipe].write_package(plan, folder)
        report["mode"] = "created locally"
    else:
        folder = options.update.expanduser()
        changes = update_package(options.recipe, plan, folder, source_roots, apply=options.apply)
        report["mode"] = "local update" if options.apply else "update preview"
        report["delta"] = changes

    # This fingerprint lets the reader compare the local file record with its Newton copy.
    snapshot_bytes = (folder / "source-snapshot.json").read_bytes()
    report["destination"] = str(folder.resolve())
    report["snapshot_sha256"] = hashlib.sha256(snapshot_bytes).hexdigest()
    if "delta" in report and report["delta"]["applied"]:
        report["previous_snapshot_sha256"] = json.loads(snapshot_bytes)["previous_snapshot_sha256"]
    return report


# -------- Show which files travel and what to check on Newton --------


def display(report):
    recipe = report["recipe"]
    if "experiment" in report:
        recipe += f" ({report['experiment']})"
    print(
        f"{recipe} | {report['mode']} | {report['file_count']} files, "
        f"{report['total_bytes'] / 1_000_000:.1f} MB"
    )
    if "destination" in report:
        print(report["destination"])
    if "delta" in report:
        delta = report["delta"]
        for label in ("added", "changed", "removed"):
            print(f"{label.capitalize()} ({len(delta[label])})")
            for path in delta[label]:
                print(f"  {path}")
        print(f"Unchanged: {delta['unchanged']}")
    if "previous_snapshot_sha256" in report:
        print("Previous snapshot SHA-256:", report["previous_snapshot_sha256"])
    if "snapshot_sha256" in report:
        print("Local snapshot SHA-256:", report["snapshot_sha256"])
    if "newton_workspace" in report:
        print("Newton target: execution/" + report["newton_workspace"] + "/")
        print("Preview paths there with python3 -B newton_layout.py before submitting.")
    else:
        print("Standalone layout. Use --workspace for migrated recipes before uploading to execution/.")
    sections = (
        ("In the upload folder", "packaged"),
        ("Newton needs", "newton_needs"),
        ("Verify on Newton", "verify"),
    )
    for label, key in sections:
        print(label)
        for entry in report[key]:
            print(indent(entry, "  "))


def main(argv=None):
    options = read_command_line_options(argv)
    try:
        report = prepare(options)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Preparation stopped: {error}") from error
    if options.json:
        print(json.dumps(report, indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
