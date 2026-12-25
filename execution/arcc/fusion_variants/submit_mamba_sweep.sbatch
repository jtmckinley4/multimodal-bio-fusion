#!/usr/bin/env bash
# Invoke with bash on the login node. Only the explicit submit action queues jobs.
#
# Mina's 2026-12-09 comment on slide 12 asks for the recurrence at hidden width 256 and 512
# and at state size 128, and says state 128 should run at one seed first, with two more only
# if that seed is worth it. Her gate is honoured here rather than in the model code: the
# submit action launches the seed-0 rows of batches.tsv only, which is rows 0, 3, 6 and 9,
# one per benchmark. That is 12 fits instead of 36. The seeds action adds seeds 1 and 2 once
# the first wave has been read.
set -euo pipefail
cd "$(dirname "$0")"
export ARCC_PROJECT_ROOT="$(pwd -P)"
export ARCC_ANACONDA_MODULE="${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
export ARCC_CONDA_ENV="${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
export ARCC_CACHE_ROOT="${ARCC_CACHE_ROOT:-$HOME/multi-modal-fusion/encoder-swaps/Code/stage3/embeddings}"
record="${ARCC_RESULTS_ROOT:-outputs}/mamba-sweep-jobs.tsv"
action="${1:-check}"
case "$action" in
    jobs)
        cat "$record"
        sacct -X -j "$(cut -f2 "$record" | paste -sd, -)" --format=JobID,JobName%24,State,Elapsed,ExitCode
        exit ;;
    check|submit|seeds) ;;
    *) echo "Usage: bash submit_mamba_sweep.sbatch [check|submit|seeds|jobs]" >&2; exit 2 ;;
esac
"$ARCC_CONDA_ENV/bin/python" -B run_fusion_variants.py --verify-only
for benchmark in ecoli_proteins cov_vac_degradation fungal_expression mrna_stability; do
    for encoder in ntv2_100m rnafm esm2_8m; do
        meta="$ARCC_CACHE_ROOT/$benchmark/$encoder/meta.json"
        [[ -s "$meta" ]] || { echo "Missing $meta. Check ARCC_CACHE_ROOT." >&2; exit 1; }
    done
done
echo "Found 12 cache metadata files. The compute job checks the rows and shard checksums."
[[ $action == check ]] && exit 0
mkdir -p "${ARCC_RESULTS_ROOT:-outputs}/logs"
opts=(--parsable --account="${ARCC_ACCOUNT:-igaribay}" --partition=normal --qos=normal
      --exclude=evc46 --gres=gpu:nvidia_h100_pcie:1 --cpus-per-task=4 --mem=64G
      --chdir="$ARCC_PROJECT_ROOT")
if [[ $action == seeds ]]; then
    # The remaining seeds, only after the first wave has been read and judged worth it.
    [[ -s "$record" ]] || { echo "Run submit first; no first wave recorded." >&2; exit 1; }
    active=$(squeue -h -u "$USER" -n sweep-check,sweep-s0,sweep-s12 -o '%i')
    [[ -z "$active" ]] || { echo "Already queued: $active" >&2; exit 1; }
    array=$(sbatch "${opts[@]}" --time=1-00:00:00 --job-name=sweep-s12 \
        --array=1,2,4,5,7,8,10,11%2 newton_fusion_variants.sbatch --mamba-sweep)
    printf 'sweep-s12\t%s\n' "${array%%;*}" | tee -a "$record"
    exit 0
fi
active=$(squeue -h -u "$USER" -n sweep-check,sweep-s0,sweep-s12 -o '%i')
[[ -z "$active" ]] || { echo "Already queued: $active" >&2; exit 1; }
# Exclusive creation also prevents a second submission after a partial launch.
(set -C; : > "$record") || { echo "Inspect $record before retrying." >&2; exit 1; }
check=$(sbatch "${opts[@]}" --time=01:00:00 --job-name=sweep-check \
    newton_fusion_variants.sbatch --verify-inputs)
check=${check%%;*}
printf 'sweep-check\t%s\n' "$check" | tee -a "$record"
array=$(sbatch "${opts[@]}" --time=1-00:00:00 --job-name=sweep-s0 \
    --dependency="afterok:$check" --kill-on-invalid-dep=yes --array=0,3,6,9%2 \
    newton_fusion_variants.sbatch --mamba-sweep)
printf 'sweep-s0\t%s\n' "${array%%;*}" | tee -a "$record"
