#!/usr/bin/env python
"""
shrink_tmall_features.py - turn SpikeNet's time-varying Tmall features into a small per-node file
==================================================================================================
SpikeNet's tmall.npy is [T_f, N, D] (one DeepWalk embedding per snapshot; ~3.5 GB for 19 x 577,314 x 80).
The streaming pipeline only uses each node's features at the snapshot in which the node ARRIVES (its first
edge), so this keeps exactly those rows -> [N, D] (~185 MB), small enough for Google Drive.

Run on your laptop (needs numpy + pandas), next to the downloaded files:
    python shrink_tmall_features.py --edges tmall.txt --feats tmall.npy --out tmall_small.npy
Then upload tmall_small.npy to  My Drive/DScMinorScripts/data/tmall/tmall.npy  (rename it to tmall.npy).
(If the Aliyun file came as tmall.txt-something, rename it to tmall.npy first - SpikeNet README.)

Snapshot of a node = rank of its first edge time among the distinct edge times, divided by the merge
factor k = ceil(#times / T_f) (Tmall: 186 raw times, 19 snapshots -> k = 10, as in SpikeNet's dataset.py).
"""
import argparse

import numpy as np
import pandas as pd

p = argparse.ArgumentParser()
p.add_argument("--edges", default="tmall.txt")
p.add_argument("--feats", default="tmall.npy")
p.add_argument("--out", default="tmall_small.npy")
a = p.parse_args()

try:                                                   # whitespace-separated (SpikeNet) or comma-separated
    e = pd.read_csv(a.edges, sep=r"\s+", header=None, usecols=[0, 1, 2], dtype=str)
    if e[2].isna().any() or e[0].str.contains(",").any():
        raise ValueError
except ValueError:
    e = pd.read_csv(a.edges, sep=",", header=None, usecols=[0, 1, 2], dtype=str, skipinitialspace=True)
if not e.iloc[0, 0].isdigit():
    e = e.iloc[1:]
src, dst = e[0].astype(np.int64).values, e[1].astype(np.int64).values
t = pd.to_numeric(e[2], errors="coerce")
t = (np.unique(e[2].values, return_inverse=True)[1] if t.isna().any() else t.values).astype(np.float64)
times = np.unique(t)

X = np.load(a.feats, mmap_mode="r")
print("feature file:", X.shape, X.dtype)
if X.ndim == 2:
    raise SystemExit("already [N, D] - nothing to do, just upload it as tmall.npy")
Tf, Nf, D = X.shape
N = int(max(src.max(), dst.max())) + 1
if Nf < N:
    raise SystemExit(f"feature file has {Nf} node rows but edge ids go up to {N - 1}")
first = np.full(Nf, np.inf)
np.minimum.at(first, src, t)
np.minimum.at(first, dst, t)
has = np.isfinite(first)
rank = np.zeros(Nf, np.int64)
rank[has] = np.searchsorted(times, first[has])
k = next((kk for kk in range(len(times), 0, -1) if -(-len(times) // kk) == Tf), None)   # largest merge factor
if k is None:
    raise SystemExit(f"{len(times)} distinct times do not map onto {Tf} snapshots by a constant merge factor")
snap = np.minimum(rank // k, Tf - 1)
print(f"{len(times)} distinct times, {Tf} snapshots -> merge factor {k}")

out = np.zeros((Nf, D), np.float32)
for s in range(Tf):
    ids = np.nonzero(has & (snap == s))[0]
    if ids.size:
        out[ids] = X[s][ids]
    print(f"  snapshot {s + 1}/{Tf}: {ids.size} nodes")
np.save(a.out, out)
print(f"saved {a.out}: {out.shape}, {out.nbytes / 1e6:.0f} MB  ({int((~has).sum())} nodes without edges -> zeros)")
