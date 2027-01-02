#!/usr/bin/env bash
#SBATCH --account=igaribay
#SBATCH --partition=highgpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --time=00:45:00
set -eo pipefail
umask 077
cd -P "${SLURM_SUBMIT_DIR:?}"
case "${1:-}" in
    4|8) workers=$1 ;;
    *) exit 2 ;;
esac
test "$workers" = "${SLURM_GPUS_ON_NODE:?}"
sha256sum --quiet -c benchmark.sha256
base=$(cd -P "$HOME/multi-modal-fusion" && pwd -P)
root="$base/execution/regbn"
export CHECKPOINT="$base/archive/optimization/regbn/1339629_0/R2.checkpoint.pt"
echo "64cd9b4760d569e53eda7c19d407f7044e583b40e3ba9e50b5f090addcbd3442  $CHECKPOINT" | sha256sum -c -
(
    cd "$root"
    echo '4327b7238a07929fc17448a6e681ae55a8395a18a9f64f88152077246b2dcd54  SHA256SUMS' | sha256sum -c -
    sha256sum --quiet -c SHA256SUMS
)
layout=$(cd "$root" && python3 -B newton_layout.py --shell regbn)
eval "$layout"
# Import the pinned runner by the same physical path it uses for source hashes.
test "$root" -ef "${ARCC_PROJECT_ROOT:?}"
root="$ARCC_PROJECT_ROOT"
module load anaconda/anaconda-2024.10
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$HOME/.conda/envs/biofusion-arcc"
set -u
export PYTHONPATH="$root:$root/Code:$PWD"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
exec python -u -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$workers" \
    "$PWD/benchmark_regbn_shards.py"
