#!/usr/bin/env bash
#SBATCH --account=igaribay
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --exclude=evc46
#SBATCH --output=outputs/logs/selective-%A_%a.out
#SBATCH --error=outputs/logs/selective-%A_%a.err
set -euo pipefail
: "${SLURM_JOB_ID:?Use an allocated job}"
: "${SLURM_SUBMIT_DIR:?Submit from the prepared directory}"
cd "$SLURM_SUBMIT_DIR"
sha256sum --check --quiet SHA256SUMS
module load "${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -B -c 'import numpy, torch; assert torch.cuda.device_count()==1, "Require one visible GPU"; print(torch.cuda.get_device_name(0))'
python -B -u execution/arcc/selective_correction/run.py "$@" --seed "${SLURM_ARRAY_TASK_ID:-0}" --device cuda
