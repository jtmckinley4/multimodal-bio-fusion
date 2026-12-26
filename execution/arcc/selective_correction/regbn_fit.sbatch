#!/usr/bin/env bash
#SBATCH --account=igaribay
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=7-00:00:00
#SBATCH --exclude=evc26,evc38,evc46
#SBATCH --output=outputs/logs/regbn-%A_%a.out
#SBATCH --error=outputs/logs/regbn-%A_%a.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the RegBN package root}"
test "$(cat workspace.txt)" = regbn
sha256sum --check --quiet SHA256SUMS
module load "${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -B -c 'import numpy, torch; assert torch.cuda.device_count()==1, "Require one visible GPU"; print(torch.cuda.get_device_name(0))'
exec python -B -u execution/arcc/selective_correction/run.py "$1" \
    --device cuda --seed "${SLURM_ARRAY_TASK_ID:?Use array indices 0, 1 or 2}" \
    --action fit --arms R0 R1 R2 R3 --mina-regbn --checked-regbn --resume
