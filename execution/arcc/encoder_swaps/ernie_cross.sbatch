#!/bin/bash -l
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
echo "${1:?package checksum}  SHA256SUMS" | sha256sum -c -
sha256sum -c SHA256SUMS
module load anaconda/anaconda-2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/.conda/envs/biofusion-arcc"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
if [[ $2 == check ]]; then
    exec python -B -u ernie_cross.py --check
fi
[[ $2 == train ]] || exit 2
exec python -B -u ernie_cross.py --index "${SLURM_ARRAY_TASK_ID:?}"
