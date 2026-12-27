#!/usr/bin/env bash
# Run from the Newton login shell. This preview never invokes sbatch.
set -euo pipefail
cd "$HOME/multi-modal-fusion/execution/selective-correction"
test "$(cat workspace.txt)" = selective-correction
printf '%s  SHA256SUMS\n' c8020cac0119844856291ee65fc28b1af9b9883561dea93cc810e637f3ab776a | sha256sum -c -
sha256sum --quiet -c SHA256SUMS
launcher=execution/arcc/selective_correction/pilot.sbatch
bash -n "$launcher"
out=../../results/selective-correction
test -d "$out/logs"
test -w "$out/logs"
queue=$(squeue -h -r -u "$USER" -o '%j %T')
if grep -Eq '^rpi2241-pilot(-check)? ' <<< "$queue"; then
    echo "An RPI2241 pilot is already queued." >&2
    exit 1
fi
for seed in 0 1 2; do
    folder="$out/selective-attention/rpi-protein/P1/seed$seed"
    for arm in A1 A2 B; do
        if compgen -G "$folder/$arm.*" >/dev/null; then
            echo "Existing $arm files in $folder. Review before resuming." >&2
            exit 1
        fi
        echo "Planned: $folder/$arm.json"
    done
done
# The existing launcher supplies the allocation, one H100 and seed from the array index.
cat <<'PLAN'
Preview only. The following two commands have not been run.
check=$(sbatch --parsable --job-name=rpi2241-pilot-check --time=01:00:00 --exclude=evc26,evc38,evc46 --array=0 execution/arcc/selective_correction/pilot.sbatch rpi-protein --action check --arms A1 A2 B --policy P1 --target 32)
[[ "$check" =~ ^[0-9]+$ ]] && sbatch --job-name=rpi2241-pilot --dependency=afterok:"$check" --kill-on-invalid-dep=yes --array=0-2%2 --time=1-00:00:00 --exclude=evc26,evc38,evc46 execution/arcc/selective_correction/pilot.sbatch rpi-protein --action fit --arms A1 A2 B --policy P1 --target 32
PLAN
