#!/bin/bash
# Runs the one-time setup (own conda + env/) and downloads ogbn-arxiv on a COMPUTE node of the short partition (CPU nodes, max 2 h).
# Submit from the Baselines folder (e.g. cd ~/AdhavanSV/DScMinorScripts/Baselines):   mkdir -p logs && sbatch hpc/setup.slurm
#SBATCH --job-name=egc_setup
#SBATCH --partition=short
#SBATCH --qos=4node_qos                # your account may use 4node_qos (CPU) and gpu_qos (GPU)
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -o logs/%x.%j.out
#SBATCH -e logs/%x.%j.err
set -eo pipefail
BASE=$(cd "${SLURM_SUBMIT_DIR:-$PWD}/.." && pwd)    # the project folder (submit from its Baselines/ folder)
[ -f "$BASE/Baselines/bl_common.py" ] || { echo "submit this job from the Baselines folder (cd .../DScMinorScripts/Baselines)"; exit 2; }
echo "setup job $SLURM_JOB_ID on $(hostname), $(date)"
if ! curl -sI --max-time 15 https://pypi.org >/dev/null; then
    echo "NO INTERNET on this compute node -> run setup_env.sh and prefetch.py on the login node instead"; exit 3
fi
bash "$BASE/Baselines/hpc/setup_env.sh"
PYTHONNOUSERSITE=1 "$BASE/env/bin/python" "$BASE/Baselines/hpc/prefetch.py" ogbn-arxiv-real
echo "setup finished $(date)"
