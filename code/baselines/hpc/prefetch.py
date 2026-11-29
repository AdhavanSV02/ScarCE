"""Download (and pre-process) datasets on the HPC LOGIN node, because the compute nodes may have no internet.

Usage:
    ~/AdhavanSV/DScMinorScripts/env/bin/python ~/AdhavanSV/DScMinorScripts/Baselines/hpc/prefetch.py ogbn-arxiv-real
    ~/AdhavanSV/DScMinorScripts/env/bin/python ~/AdhavanSV/DScMinorScripts/Baselines/hpc/prefetch.py ogbn-arxiv-real,reddit,tmall,ogbn-products
Datasets go to --data (default: the data/ folder next to Baselines/, i.e. ~/AdhavanSV/DScMinorScripts/data).
"""
import argparse
import builtins
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # the Baselines folder (bl_common.py)
import bl_common as C                               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("datasets", help="comma list of: " + ", ".join(C.DATASETS))
p.add_argument("--data", default=os.path.join(os.path.dirname(os.path.dirname(HERE)), "data"))
a = p.parse_args()
os.makedirs(a.data, exist_ok=True)
builtins.input = lambda *args, **kw: "y"           # OGB asks before downloading files > 1 GB (ogbn-products)

for name in [s.strip() for s in a.datasets.split(",") if s.strip()]:
    t0 = time.time()
    raw = C.load_dataset(name, a.data)
    feats = "no features" if raw.x is None else f"{raw.x.shape[1]} features"
    print(f"[ok] {name}: {raw.y.shape[0]:,} nodes, {raw.edge_index.shape[1]:,} edges, {feats}, "
          f"{'node time' if raw.time is not None else 'no node time'}  ({time.time() - t0:.0f} s)  -> {a.data}")
