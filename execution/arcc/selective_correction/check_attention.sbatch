#!/usr/bin/env bash
#SBATCH --job-name=attention-check
#SBATCH --account=igaribay
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=evc26,evc38,evc46
#SBATCH --output=outputs/logs/attention-check-%j.out
#SBATCH --error=outputs/logs/attention-check-%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the package root}"
test "$(cat workspace.txt)" = selective-correction
sha256sum --check --quiet SHA256SUMS
module load "${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cache="${ARCC_PAIR_CACHE_ROOT:-$HOME/multi-modal-fusion/partner-tasks-rpi2241-newton/inputs/pair_entities}"
python -B -u execution/arcc/selective_correction/check_attention.py "${1:?Specify rpi-rna or rpi-protein}" --cache "$cache"
