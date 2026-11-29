#!/bin/bash
# One-time setup on the IISER TVM HPC (Padmanabha), run on a compute node (interactive job or hpc/setup.slurm);
# use the login node only if the compute nodes have no internet. Everything stays inside ONE folder:
#   <project folder>/        (the folder that holds Baselines/, e.g. ~/AdhavanSV/DScMinorScripts; found automatically)
#       Baselines/  egc/     the code (copied from Google Drive)
#       env/                 the Python environment with all packages
#       data/                the datasets (hpc/prefetch.py)
#       cache/               pip and conda download caches
#       miniforge3/          our own conda (the cluster's conda / "base" is never used)
# Usage:   bash ~/AdhavanSV/DScMinorScripts/Baselines/hpc/setup_env.sh
# Needs internet. Takes ~10-15 min and ~7 GB. Safe to run again (skips what is already there).
set -euo pipefail
PROJ=${PROJ:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}     # this file is <PROJ>/Baselines/hpc/setup_env.sh
ENV=$PROJ/env
mkdir -p "$PROJ"/{Baselines/hpc,egc,data,cache/pip,cache/conda_pkgs}
export PIP_CACHE_DIR=$PROJ/cache/pip CONDA_PKGS_DIRS=$PROJ/cache/conda_pkgs

# Our OWN conda (Miniforge) inside the project folder: the cluster's conda and its "base" environment are never
# used. The installer runs in batch mode (-b), so it does not touch ~/.bashrc either.
if [ ! -x "$PROJ/miniforge3/bin/conda" ]; then
    echo "[setup] installing Miniforge in $PROJ/miniforge3"
    URL=https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
    (wget -q -O "$PROJ/cache/miniforge.sh" "$URL" || curl -sSL -o "$PROJ/cache/miniforge.sh" "$URL")
    env -u PYTHONPATH -u CONDA_PREFIX bash "$PROJ/cache/miniforge.sh" -b -p "$PROJ/miniforge3"
fi
CONDA=$PROJ/miniforge3/bin/conda
export CONDARC=$PROJ/miniforge3/.condarc            # ignore any ~/.condarc of the (possibly shared) account
export PYTHONNOUSERSITE=1                           # ignore packages installed in ~/.local
unset PYTHONPATH

if [ ! -x "$ENV/bin/python" ]; then
    echo "[setup] creating the environment $ENV (Python 3.11)"
    "$CONDA" create -y -p "$ENV" -c conda-forge --override-channels python=3.11
fi
PY=$ENV/bin/python

# PyTorch 2.5.1 built for CUDA 11.8: supports the P100 (Pascal, sm_60) and older NVIDIA drivers (>= 450.80).
# Newer PyTorch builds for CUDA 12.8+ no longer support Pascal GPUs.
"$PY" -m pip install --upgrade pip
"$PY" -m pip install "torch==2.5.1" --index-url https://download.pytorch.org/whl/cu118
"$PY" -m pip install "numpy<2" scipy pandas scikit-learn matplotlib "torch_geometric==2.6.1" ogb

"$PY" - <<'PY'
import sys, torch, torch_geometric, ogb, numpy
print("[setup] python", sys.executable)
print("[setup] torch", torch.__version__, "| CUDA build", torch.version.cuda, "| torch_geometric",
      torch_geometric.__version__, "| ogb", ogb.__version__, "| numpy", numpy.__version__)
print("[setup] done. (The GPU is only visible inside a gpu job; the job log checks it.)")
PY
echo "[setup] use it with:  $PY   (or: conda activate $ENV)"
