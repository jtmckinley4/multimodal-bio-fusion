#!/usr/bin/env bash
#SBATCH --job-name=regbn-bench
#SBATCH --account=igaribay
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --exclude=evc46
#SBATCH --output=outputs/logs/benchmark-%j.out
#SBATCH --error=outputs/logs/benchmark-%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the RegBN package root}"
test "$(cat workspace.txt)" = regbn
sha256sum --check --quiet SHA256SUMS
module load "${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
cache="${ARCC_CACHE_ROOT:-}"
if [[ -z "$cache" ]]; then
    for path in "$HOME/multi-modal-fusion/embeddings/coding-sequences" \
                "$HOME/multi-modal-fusion/encoder-swaps/Code/stage3/embeddings"; do
        [[ -d "$path" ]] || continue
        if [[ -n "$cache" ]] && ! [[ "$cache" -ef "$path" ]]; then
            echo "Two coding caches found. Set ARCC_CACHE_ROOT explicitly." >&2
            exit 1
        fi
        cache="$path"
    done
fi
[[ -d "$cache/ecoli_proteins" && -d "$cache/mrna_stability" ]] || {
    echo "Missing coding cache under $cache" >&2
    exit 1
}
# Separate processes release the previous model and CUDA allocator between comparisons.
for arm in R2 R3; do
    for dataset in ecoli-rna stability; do
        python -B -u execution/arcc/selective_correction/benchmark_regbn.py \
            "$dataset" "$arm" --cache "$cache"
    done
done
