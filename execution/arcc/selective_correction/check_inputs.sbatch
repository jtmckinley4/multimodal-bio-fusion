#!/usr/bin/env bash
#SBATCH --account=igaribay
#SBATCH --partition=normal
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:nvidia_h100_pcie:1
#SBATCH --exclude=evc46
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/logs/check-%j.out
#SBATCH --error=outputs/logs/check-%j.err
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the package root}"
sha256sum --check --quiet SHA256SUMS
module load "${ARCC_ANACONDA_MODULE:-anaconda/anaconda-2024.10}"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ARCC_CONDA_ENV:-$HOME/.conda/envs/biofusion-arcc}"
set -u
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
python -B -c 'import numpy, torch; assert torch.cuda.device_count()==1; print(torch.__version__, torch.cuda.get_device_name(0))'
root="$HOME/multi-modal-fusion"
coding="${ARCC_CACHE_ROOT:-$root/encoder-swaps/Code/stage3/embeddings}"
pairs="${ARCC_PAIR_CACHE_ROOT:-$root/partner-tasks-rpi2241-newton/inputs/pair_entities}"
failed=0
check_inputs() {
    local name="$1" cache="$2"
    shift 2
    echo "Checking $name using $cache ($*)"
    if python -B -u execution/arcc/selective_correction/run.py "$name" --cache "$cache" \
        --action check --device cuda --seed 0 --arms "$@"; then
        echo "PASS $name $*"
    else
        echo "FAIL $name $*"
        failed=1
    fi
}
case "$(cat workspace.txt)" in
    selective-correction)
        for name in ecoli-protein ecoli-rna stability; do
            check_inputs "$name" "$coding" T0 T1 T2 T3 T4 T5
        done
        check_inputs ecoli-rna "$coding" A0 A1 A2 B C D E S
        for name in rpi-rna rpi-protein; do
            check_inputs "$name" "$pairs" A0 A1 A2 B D E S
        done ;;
    regbn)
        for name in ecoli-rna stability; do
            check_inputs "$name" "$coding" R0 R1 R2 R3 --mina-regbn
        done
        for name in rpi-rna rpi-protein; do
            check_inputs "$name" "$pairs" R0 R1 R2 R3 --mina-regbn
        done ;;
    *) echo "Unknown workspace" >&2; exit 2 ;;
esac
exit "$failed"
