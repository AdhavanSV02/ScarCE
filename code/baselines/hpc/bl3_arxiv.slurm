#!/bin/bash
# Baseline 3 (pseudo-labels: ensemble vs each expert vs self-training vs oracle) on ogbn-arxiv-real, seed 1 by default (SEEDS=...), one P100 of the gpu partition.
# Submit from the Baselines folder (e.g. cd ~/AdhavanSV/DScMinorScripts/Baselines):   mkdir -p logs && sbatch hpc/bl3_arxiv.slurm
#SBATCH --job-name=bl3_arxiv
#SBATCH --partition=gpu
#SBATCH --qos=gpu_qos                  # your account may use 4node_qos (CPU) and gpu_qos (GPU)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=23:00:00
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
##SBATCH --mail-type=END,FAIL
##SBATCH --mail-user=<username>@iisertvm.ac.in

set -eo pipefail
BASE=$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)    # the project folder (submit from its Baselines/ folder)
[ -f "$BASE/Baselines/bl_common.py" ] || { echo "submit this job from the Baselines folder (cd .../DScMinorScripts/Baselines)"; exit 2; }
PY=$BASE/env/bin/python                          # the environment made by hpc/setup_env.sh
DATA=$BASE/data                                  # where hpc/prefetch.py put the datasets
RESULTS=$BASE/Baselines/results/bl3              # same layout as the notebook (results/bl3/<run>/)
SEEDS=${SEEDS:-1}                                # seed(s): sbatch --export=ALL,SEEDS=2 ...  (or SEEDS=2,3: run one after another)
unset PYTHONPATH
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4} PIP_CACHE_DIR=$BASE/cache/pip
cd "$BASE/Baselines"

echo "job $SLURM_JOB_ID on $(hostname), $(date), seeds $SEEDS"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
"$PY" - <<'PY'
import torch
assert torch.cuda.is_available(), "no GPU visible to PyTorch (driver too old for this build, or no GPU allocated)"
cap = torch.cuda.get_device_capability(0)
print("torch", torch.__version__, "| GPU", torch.cuda.get_device_name(0), "| capability", cap,
      "| supported", torch.cuda.get_arch_list())
assert f"sm_{cap[0]}{cap[1]}" in torch.cuda.get_arch_list(), "this PyTorch build does not support this GPU"
PY

"$PY" -u bl3_pseudolabels.py --datasets ogbn-arxiv-real --seeds "$SEEDS" --data "$DATA" --results "$RESULTS"
echo "finished $(date)"
