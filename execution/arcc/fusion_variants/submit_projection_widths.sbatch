#!/usr/bin/env bash
# Invoke with bash on the login node. Only the explicit submit action queues jobs.
set -euo pipefail
cd "$(dirname "$0")"
export ARCC_PROJECT_ROOT="$(pwd -P)"
export ARCC_ANACONDA_MODULE="${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
export ARCC_CONDA_ENV="${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
export ARCC_CACHE_ROOT="${ARCC_CACHE_ROOT:-$HOME/multi-modal-fusion/encoder-swaps/Code/stage3/embeddings}"
record="${ARCC_RESULTS_ROOT:-outputs}/projection-jobs.tsv"
case "${1:-check}" in
    jobs)
        cat "$record"
        sacct -X -j "$(cut -f2 "$record" | paste -sd, -)" --format=JobID,JobName%24,State,Elapsed,ExitCode
        exit ;;
    check|submit) ;;
    *) echo "Usage: bash submit_projection_widths.sh [check|submit|jobs]" >&2; exit 2 ;;
esac
"$ARCC_CONDA_ENV/bin/python" -B run_fusion_variants.py --verify-only
for benchmark in ecoli_proteins cov_vac_degradation fungal_expression mrna_stability; do
    for encoder in ntv2_100m rnafm esm2_8m; do
        meta="$ARCC_CACHE_ROOT/$benchmark/$encoder/meta.json"
        [[ -s "$meta" ]] || { echo "Missing $meta. Check ARCC_CACHE_ROOT." >&2; exit 1; }
    done
done
echo "Found 12 cache metadata files. The compute job checks the rows and shard checksums."
[[ ${1:-check} == submit ]] || exit 0
mkdir -p "${ARCC_RESULTS_ROOT:-outputs}/logs"
active=$(squeue -h -u "$USER" -n t49-check,t49-widths -o '%i')
[[ -z "$active" ]] || { echo "Already queued: $active" >&2; exit 1; }
# Exclusive creation also prevents a second submission after a partial launch.
(set -C; : > "$record") || { echo "Inspect $record before retrying." >&2; exit 1; }
opts=(--parsable --account="${ARCC_ACCOUNT:-igaribay}" --partition=normal --qos=normal
      --exclude=evc46 --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task=4 --mem=64G
      --chdir="$ARCC_PROJECT_ROOT")
check=$(sbatch "${opts[@]}" --time=01:00:00 --job-name=t49-check \
    newton_fusion_variants.sbatch --verify-inputs)
check=${check%%;*}
printf 't49-check\t%s\n' "$check" | tee -a "$record"
array=$(sbatch "${opts[@]}" --time=1-00:00:00 --job-name=t49-widths \
    --dependency="afterok:$check" --kill-on-invalid-dep=yes --array=0-11%2 \
    newton_fusion_variants.sbatch --projection-widths)
printf 't49-widths\t%s\n' "${array%%;*}" | tee -a "$record"
