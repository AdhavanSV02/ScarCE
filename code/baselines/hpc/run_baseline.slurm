#!/bin/bash
# ANY baseline (1, 2, 3) on ANY dataset, one GPU of the gpu partition. Choose with --export when submitting:
#   cd ~/AdhavanSV/DScMinorScripts/Baselines
#   sbatch -J bl3_reddit --export=ALL,BL=3,DATASET=reddit,SEEDS=1 hpc/run_baseline.slurm
#   sbatch -J bl2_tmall  --export=ALL,BL=2,DATASET=tmall          hpc/run_baseline.slurm
#   optional: EXTRA="--light"  (any other flags of the chosen script)
# An unfinished run (same dataset / seed / settings) continues from its last saved step.
#SBATCH --job-name=baseline
#SBATCH --partition=gpu
#SBATCH --qos=gpu_qos
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=23:00:00
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err

set -eo pipefail
BL=${BL:?"set BL=1, 2 or 3 (sbatch --export=ALL,BL=...)"}
DATASET=${DATASET:?"set DATASET=ogbn-arxiv-real | reddit | tmall | ogbn-products"}
SEEDS=${SEEDS:-1}
EXTRA=${EXTRA:-}
case "$BL" in
    1) SCRIPT=bl1_condensation.py ;;
    2) SCRIPT=bl2_features.py ;;
    3) SCRIPT=bl3_pseudolabels.py ;;
    *) echo "BL must be 1, 2 or 3"; exit 2 ;;
esac

BASE=$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)    # the project folder (submit from its Baselines/ folder)
[ -f "$BASE/Baselines/bl_common.py" ] || { echo "submit this job from the Baselines folder (cd .../DScMinorScripts/Baselines)"; exit 2; }
PY=$BASE/env/bin/python
DATA=$BASE/data
RESULTS=$BASE/Baselines/results/bl$BL
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PIP_CACHE_DIR=$BASE/cache/pip
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True       # less GPU memory fragmentation
cd "$BASE/Baselines"

echo "job $SLURM_JOB_ID on $(hostname), $(date): baseline $BL, dataset $DATASET, seeds $SEEDS, extra '$EXTRA'"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "no GPU visible to PyTorch"
cap = torch.cuda.get_device_capability(0)
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), "| capability", cap)
assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list(), "this PyTorch build does not support this GPU"
PY

"$PY" -u "$SCRIPT" --datasets "$DATASET" --seeds "$SEEDS" --data "$DATA" --results "$RESULTS" $EXTRA
echo "finished $(date)"
