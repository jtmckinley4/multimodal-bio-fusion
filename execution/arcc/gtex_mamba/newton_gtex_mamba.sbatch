#!/usr/bin/env bash
# Supply the account, partition, walltime, CPUs, RAM and one H100. Extraction and training
# both need the GPU: extraction runs the two frozen encoders over the pilot's three streams.
# Submit from the prepared GTEx workspace after creating outputs/logs.
#SBATCH --job-name=gtex-mamba
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=outputs/logs/gtex-%j.out
#SBATCH --error=outputs/logs/gtex-%j.err

set -euo pipefail
: "${SLURM_JOB_ID:?Allocated Slurm job required}"
: "${ARCC_PROJECT_ROOT:?Absolute path to the prepared GTEx workspace}"
: "${ARCC_ANACONDA_MODULE:?Installed Newton Anaconda module}"
: "${ARCC_CONDA_ENV:?Path to the prepared Conda environment}"

cd "$ARCC_PROJECT_ROOT"
if (( ${CONDA_SHLVL:-0} > 0 )); then
    ARCC_BOOTSTRAP_CONDA_BASE=$(conda info --base)
    source "$ARCC_BOOTSTRAP_CONDA_BASE/etc/profile.d/conda.sh"
fi
module load "$ARCC_ANACONDA_MODULE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$ARCC_CONDA_ENV"

export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OMP_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export MKL_NUM_THREADS="$OPENBLAS_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$OPENBLAS_NUM_THREADS"
printf 'Using Python: %s on %s\n' "$(command -v python)" "$(hostname)"
python -m pip freeze > "${ARCC_RESULTS_ROOT:-outputs}/logs/environment-${SLURM_JOB_ID}.txt"
# A job array with no arguments trains the batches.tsv row its task index names. The
# extraction job is submitted once, by hand, with --extract.
if [[ $# -eq 0 && -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    set -- --batch "$SLURM_ARRAY_TASK_ID"
fi
python -B -u run_gtex_mamba.py --expected-gpu "${ARCC_EXPECTED_GPU:-NVIDIA H100 PCIe}" "$@"
