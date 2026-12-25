#!/usr/bin/env bash
# Run from the centralized fungal gate workspace. With no argument this only checks inputs.
set -euo pipefail
action=${1:-check}
case "$action" in check|submit|jobs) ;; *) echo "Usage: bash fungal_gates.sh [check|submit|jobs]" >&2; exit 2 ;; esac
cd "$(dirname "${BASH_SOURCE[0]}")"
export ARCC_PROJECT_ROOT="$PWD"
export ARCC_ANACONDA_MODULE=anaconda/anaconda-2024.10
export ARCC_CONDA_ENV="$HOME/.conda/envs/biofusion-arcc"
export ARCC_KERNEL=biofusion-arcc
export ARCC_EXPECTED_GPU="NVIDIA H100 PCIe"
layout=$(python3 -B newton_layout.py --shell fungal-gates)
eval "$layout"
receipt="$ARCC_RESULTS_ROOT/fungal-gates-jobs.tsv"

if [[ $action == jobs ]]; then
    if [[ -s $receipt ]]; then
        cat "$receipt"
        ids=$(awk 'NR>1 {print $2}' "$receipt" | paste -sd, -)
        if [[ -n $ids ]]; then
            sacct -X -j "$ids" --format=JobID,JobName%30,State,Elapsed,ExitCode
        fi
    else
        echo "No submission receipt in $ARCC_RESULTS_ROOT."
    fi
    exit 0
fi

py="$ARCC_CONDA_ENV/bin/python"
printf '%s  %s\n' "${ARCC_SNAPSHOT_SHA256:?Set the SHA-256 printed by prepare.py}" source-snapshot.json | sha256sum -c -
"$py" -B run_fusion_study.py --verify-only
"$py" -B - "$ARCC_REFERENCE_ROOT" "$ARCC_DATA_ROOT" "$ARCC_CACHE_ROOT" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
dataset = Path(sys.argv[2]) / "Fungal_expression.csv"
cache = Path(sys.argv[3]) / "fungal_expression"
if not dataset.is_file() or not cache.is_dir():
    raise SystemExit(f"Check the encoder-swaps inputs: {dataset} and {cache}")
# Reference JSONs exported previously from Chase's H100 run, in this phase/seed order.
records = hashlib.sha256()
checked = 0
for phase in ("phaseA/fungal_expression", "phaseB/fungal_expression/mrnafm"):
    for seed in range(3):
        directory = root / "outputs" / phase
        fit = directory / f"fungal_expression__mil__lambda0.01__ch100__equation__seed{seed}.json"
        if not fit.is_file():
            raise SystemExit(f"Missing MIL reference: {fit}")
        data = fit.read_bytes()
        records.update(data)
        artifact = json.loads(data)["model_artifact"]
        checkpoint = fit.with_name(artifact["file"])
        if not checkpoint.is_file() or checkpoint.stat().st_size != artifact["size_bytes"]:
            raise SystemExit(f"Missing or incomplete MIL checkpoint: {checkpoint}")
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]:
                raise SystemExit(f"MIL checkpoint checksum differs: {checkpoint}")
        checked += 1
if records.hexdigest() != "e2b8f78e4d3333b4d426924b54acdc3d3dac822418850065354e74370a91222e":
    raise SystemExit("Fungal MIL JSONs differ from the saved H100 reference run.")
print(f"{checked}/6 fungal MIL fit records and best weights verified.")
print("The notebook checks the embedding shards against the baseline fits on the compute node.")
PY
if [[ $action == check ]]; then exit 0; fi

mkdir -p "$ARCC_RESULTS_ROOT/logs"
if ! ( set -C; printf 'job\tjob_id\n' > "$receipt" ) 2>/dev/null; then
    echo "Submission receipt already exists. Inspect it with: bash fungal_gates.sh jobs" >&2
    exit 1
fi
# Record IDs as jobs are accepted, including if a later submission stops partway.
common=(--parsable --account=igaribay --qos=normal --partition=normal --exclude=evc46
        --gres=gpu:nvidia_h100_pcie:1 --chdir="$ARCC_PROJECT_ROOT"
        --output="$ARCC_RESULTS_ROOT/logs/%x-%j.out" --error="$ARCC_RESULTS_ROOT/logs/%x-%j.err")
inputs=(--study gates --benchmark fungal_expression --data-root "$ARCC_DATA_ROOT"
        --cache-root "$ARCC_CACHE_ROOT" --reference-root "$ARCC_REFERENCE_ROOT" --output-root "$ARCC_RESULTS_ROOT")
submit() {
    local label=$1 response
    shift
    response=$(sbatch "${common[@]}" --job-name="$label" "$@")
    job_id=${response%%;*}
    printf '%s\t%s\n' "$label" "$job_id" | tee -a "$receipt"
}
submit fungal-gates-check --cpus-per-task=2 --mem=8G --time=00:10:00 fusion_studies_preflight.sbatch
preflight=$job_id
for seed in 0 1 2; do
    if [[ $seed == 0 ]]; then parent=$preflight; else parent=$seed0_train; fi
    submit "fungal-gates-s$seed-train" --cpus-per-task=4 --mem=64G --time=12:00:00 \
        --dependency="afterok:$parent" newton_fusion_study.sbatch.example \
        "${inputs[@]}" --seed "$seed" --action train
    train=$job_id
    if [[ $seed == 0 ]]; then seed0_train=$train; fi
    submit "fungal-gates-s$seed-diag" --cpus-per-task=4 --mem=64G --time=04:00:00 \
        --dependency="afterok:$train" newton_fusion_study.sbatch.example \
        "${inputs[@]}" --seed "$seed" --action diagnostics
done
