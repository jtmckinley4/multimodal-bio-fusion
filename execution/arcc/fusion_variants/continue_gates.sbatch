#!/bin/bash -l
# Submit from execution/residual-feature-gates. The pilot and arrays share
# the original launcher, cache, versioned run-inputs and seed locks.
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
snapshot=${1:?expected source snapshot}
logs=../../results/residual-feature-gates/logs
echo "$snapshot  source-snapshot.json" | sha256sum -c -
if [[ $2 == verify ]]; then
    echo "${3:?expected checker digest}  $logs/verify_gate_pilot.py" | sha256sum -c -
    echo "${4:?expected pilot ledger digest}  $logs/ecoli-seed0-jobs.tsv" | sha256sum -c -
    module load "$ARCC_ANACONDA_MODULE"
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$ARCC_CONDA_ENV"
    exec python -B "$logs/verify_gate_pilot.py" "$logs/.." "$snapshot"
fi

# Keep indices identical to the original twelve benchmark/seed rows.
# Row zero belongs exclusively to the pilot.
[[ $2 == train && ${SLURM_ARRAY_TASK_ID:-} =~ ^([1-9]|10|11)$ ]] || exit 2
row=$SLURM_ARRAY_TASK_ID
benchmarks=(ecoli_proteins cov_vac_degradation fungal_expression mrna_stability)
benchmark=${benchmarks[row / 3]}
seed=$((row % 3))
for gate in masked_concat gelu mgelu context_mgelu spline centered_mgelu; do
    echo "$benchmark seed $seed $gate"
    bash -l ./newton_fusion_variants.sbatch --benchmark "$benchmark" --seed "$seed" --residual-gate "$gate"
done
