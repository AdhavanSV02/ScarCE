#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
stream_egc.py - Semi-supervised EVOLVING Graph Condensation: one pipeline for all settings / condensers / datasets
=================================================================================================================
Problem (project notes, 2 Nov 2026)
  * a graph grows over t = 1..T;  G_t = induced graph on every node that has arrived by t (V_1 c V_2 c ... c V_T,
    E_t = all edges among V_t);  features X_t may be missing;  class / feature distribution may drift
  * labels are scarce and arrive over time: k labels per class are revealed at each step (|L_t| << |V_t|)
  * at every t build G~_t with |V~_t| = r |V_t| (r << 1) such that a GCN trained ONLY on G~_t classifies G_t
    (test nodes seen so far) about as well as a GCN trained on G_t
  * only G_1..G_t and L_t may be used (nothing from the future); G~_t evolves from G~_{t-1} (warm start);
    building G~_t must be much cheaper than training a GCN on G_t
  * unlabelled nodes get pseudo-labels (ensemble of experts) instead of being dropped
  * objective: accuracy / F1 of the GCN trained on G~_t, within the budget r|V_t|, small per-step compute

The 9 settings (run_settings.py builds them; one switch at a time against the default GECC setting)
  features  --feat_mode raw | fuse | both          (fuse = FUSE embedding, the "featureless" setting)
  labels    --label_mode all   --pseudo off       (1-3: every TRAIN-split node that has arrived is labelled)
            --label_mode scarce --pseudo off      (4-6: k labels / class / step, unlabelled nodes unused)
            --label_mode scarce --pseudo ensemble (7-9: + pseudo-labels from the ensemble of experts)
            --label_mode scarce --pseudo oracle   (extra: the SAME nodes the ensemble selects, with TRUE labels
                                                   -> separates pseudo-label coverage from pseudo-label noise)
  condenser --condenser gecc (default) | dygc | bonsai | random       knn  --knn_impl tiled (default) | chunked

Per step t
  0 arrival: G_t, nodes stored in arrival order          1 features (raw | FUSE | both) + GECC hop aggregation
  2 experts on labels <= t-1 and G~_{t-1}  (only with --pseudo ensemble/oracle): lp, ls, cond_gcn, cond_proto
  3 reveal labels (k per class, or all arrived train nodes); prequential loss of the experts on the new labels
  4 combine experts (hedge) -> soft pseudo-labels, threshold tau from the prequential buffer; diagnostics vs truth
  5 condensation -> G~_t (warm start from G~_{t-1})     6 evaluation every --eval_every steps:
      cond_test_*  : GCN trained only on G~_t, tested on the test nodes of G_t (eval_runs seeds)
      full_labeled_*: GCN trained on the FULL G_t with the same labels (reference, --baselines)
      full_pseudo_* : ... with labels + the same pseudo-labels (only with pseudo-labels)

Datasets: cora citeseer pubmed flickr reddit ogbn-arxiv ogbn-arxiv-real ogbn-products elliptic dgraphfin dblp tmall
          bitcoin-alpha bitcoin-otc custom synth-dsbm  (see load_graph).  Label -1 = unlabelled context node
          (Tmall buyers, Elliptic unknown txs, DGraph-Fin background nodes): in the graph, never labelled/evaluated.
Output: <out_dir>/stream_<run_name>.json  (args, per-step logs, final summary);  stdout = the run log.
Built from stream_bonsai_tiled.py (+ run_dynamic_stream.py loaders); all condensers / experts / FUSE unchanged.
"""

import argparse
import sys
SUPPORTS_UNLABELED = True   # label -1 = unlabelled context node (see build_stream)
CODE_VERSION = "2026-11-05b"   # b: numerically stable fuzzy c-means (PubMed fuzziness 1.1 gave NaN in version a)
import json
import math
import os
import random
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
try:
    from tqdm import tqdm
except Exception:  # tqdm optional
    def tqdm(x, **k):
        return x


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# =============================================================================
# 1. DATA LOADING
# =============================================================================
@dataclass
class RawGraph:
    x: Optional[np.ndarray]
    y: np.ndarray
    edge_index: np.ndarray
    time: Optional[np.ndarray] = None
    val_mask: Optional[np.ndarray] = None
    test_mask: Optional[np.ndarray] = None


def _load_bitcoin(path):
    """SNAP soc-sign-bitcoin{alpha,otc}.csv(.gz): src,dst,rating,time.
    ASSUMPTIONS (change freely): node arrival = first incident edge time; label = 1 if the mean
    rating RECEIVED by the node is > 0 else 0 (nodes that never received a rating are dropped);
    no node features (-> use --feat_mode fuse)."""
    import pandas as pd
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    df = pd.read_csv(path, header=None, names=["src", "dst", "rating", "time"])
    ids, inv = np.unique(np.concatenate([df.src.values, df.dst.values]), return_inverse=True)
    n, E = len(ids), len(df)
    src, dst = inv[:E], inv[E:]
    first = np.full(n, np.inf)
    np.minimum.at(first, src, df.time.values)
    np.minimum.at(first, dst, df.time.values)
    s, c = np.zeros(n), np.zeros(n)
    np.add.at(s, dst, df.rating.values)
    np.add.at(c, dst, 1)
    keep = c > 0
    remap = -np.ones(n, dtype=np.int64)
    remap[keep] = np.arange(keep.sum())
    y = (s[keep] / c[keep] > 0).astype(np.int64)
    e = np.stack([remap[src], remap[dst]])
    e = e[:, (e[0] >= 0) & (e[1] >= 0)]
    return RawGraph(None, y, e, first[keep])


def _load_graph_base(args) -> RawGraph:
    name, root = args.dataset.lower(), args.data_root
    val = test = tm = None
    if name in ("cora", "citeseer", "pubmed"):
        from torch_geometric.datasets import Planetoid
        d = Planetoid(root, {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name])[0]
    elif name == "wikics":
        from torch_geometric.datasets import WikiCS
        d = WikiCS(os.path.join(root, "WikiCS"))[0]
    elif name in ("photo", "computers", "amazon-photo"):
        from torch_geometric.datasets import Amazon
        d = Amazon(root, "Photo" if "photo" in name else "Computers")[0]
    elif name == "flickr":
        from torch_geometric.datasets import Flickr
        d = Flickr(os.path.join(root, "Flickr"))[0]
    elif name == "reddit":
        from torch_geometric.datasets import Reddit2
        d = Reddit2(os.path.join(root, "Reddit2"))[0]
    elif name.startswith("ogbn-"):
        from ogb.nodeproppred import PygNodePropPredDataset
        name = {"ogbn-arxiv-real": "ogbn-arxiv"}.get(name, name)      # arxiv-real = arxiv with arrival by year
        _orig = torch.load  # torch>=2.6 / ogb weights_only workaround
        torch.load = lambda *a, **k: _orig(*a, **{**k, "weights_only": False})
        try:
            ds = PygNodePropPredDataset(name, root=root)
        finally:
            torch.load = _orig
        d, sp_ = ds[0], ds.get_idx_split()
        val = np.zeros(d.num_nodes, bool)
        test = np.zeros(d.num_nodes, bool)
        val[sp_["valid"].numpy()] = True
        test[sp_["test"].numpy()] = True
        if getattr(d, "node_year", None) is not None:
            tm = d.node_year.view(-1).numpy().astype(np.float64)
    elif name in ("bitcoin-alpha", "bitcoin-otc"):
        f = "soc-sign-bitcoinalpha.csv" if name.endswith("alpha") else "soc-sign-bitcoinotc.csv"
        return _load_bitcoin(args.custom_path or os.path.join(root, f))
    elif name == "custom":
        z = np.load(args.custom_path, allow_pickle=True)
        return RawGraph(z["x"] if "x" in z.files else None, z["y"].astype(np.int64), z["edge_index"],
                        z["time"].astype(np.float64) if "time" in z.files else None)
    else:
        raise ValueError(f"unknown dataset {name}")
    x = d.x.numpy() if getattr(d, "x", None) is not None else None
    return RawGraph(x, d.y.view(-1).numpy().astype(np.int64), d.edge_index.numpy(), tm, val, test)


# ---- extra datasets (from run_dynamic_stream.py) ------------------------------------------------------------
def _induced(keep, edge_index, *arrays):
    """keep nodes by boolean mask, relabel, drop edges with a removed endpoint."""
    remap = -np.ones(len(keep), np.int64)
    remap[keep] = np.arange(int(keep.sum()))
    e = remap[edge_index]
    e = e[:, (e[0] >= 0) & (e[1] >= 0)]
    return e, [None if a is None else a[keep] for a in arrays]


# --------------------------------------------------------------------------- loaders
_ELL_FILES = ("elliptic_txs_features.csv", "elliptic_txs_classes.csv", "elliptic_txs_edgelist.csv")


def _find_elliptic(path):
    """directory holding the three Elliptic CSVs: <path> or <path>/raw. If neither has them, download with
    torch_geometric's EllipticBitcoinDataset (same Kaggle CSVs, from data.pyg.org) into <path>/raw."""
    for d in (path, os.path.join(path, "raw")):
        if all(os.path.exists(os.path.join(d, n)) for n in _ELL_FILES):
            return d
    print(f"[elliptic] CSVs not found in {path} -> downloading via torch_geometric into {path}/raw ...")
    try:
        from torch_geometric.datasets import EllipticBitcoinDataset
    except ImportError as e:
        raise FileNotFoundError(
            f"Elliptic CSVs not in {path} and torch_geometric (>=2.3) has no EllipticBitcoinDataset. Download "
            f"{', '.join(_ELL_FILES)} from https://www.kaggle.com/datasets/ellipticco/elliptic-data-set "
            f"and put them in {path}") from e
    EllipticBitcoinDataset(path)                                  # downloads + extracts into path/raw
    return os.path.join(path, "raw")


def load_elliptic(path, unlabeled="drop"):
    import pandas as pd
    path = _find_elliptic(path)
    f = lambda n: os.path.join(path, n)
    feat = pd.read_csv(f("elliptic_txs_features.csv"), header=None)
    cls = pd.read_csv(f("elliptic_txs_classes.csv"))
    edg = pd.read_csv(f("elliptic_txs_edgelist.csv"))
    ids = feat.iloc[:, 0].values
    tstep = feat.iloc[:, 1].values.astype(np.float64)            # 1..49
    x = feat.iloc[:, 2:].values.astype(np.float32)               # 165 features
    cmap = dict(zip(cls.iloc[:, 0].values, cls.iloc[:, 1].astype(str).values))
    lab = np.array([cmap.get(i, "unknown") for i in ids])
    y = np.full(len(ids), -1, np.int64)
    y[lab == "2"] = 0                                            # licit
    y[lab == "1"] = 1                                            # illicit
    pos = pd.Series(np.arange(len(ids)), index=ids)
    ei = np.stack([pos.reindex(edg.iloc[:, 0].values).values, pos.reindex(edg.iloc[:, 1].values).values])
    ei = ei[:, ~np.isnan(ei).any(0)].astype(np.int64)
    keep = y >= 0 if unlabeled == "drop" else np.ones(len(y), bool)   # drop unknown (default) or keep them
    if unlabeled == "class":
        y[y < 0] = 2
    ei, (x, y, tstep) = _induced(keep, ei, x, y, tstep)
    print(f"[elliptic] kept {len(y)} txs ({int((y >= 0).sum())} labelled, illicit={int((y == 1).sum())}; unknown -> {unlabeled}), "
          f"{ei.shape[1]} edges, {len(np.unique(tstep))} snapshots")
    return RawGraph(x, y, ei, tstep)


def load_dgraphfin(path, unlabeled="context"):
    z = np.load(path)
    x, y, ei = z["x"].astype(np.float32), z["y"].astype(np.int64), z["edge_index"]
    if ei.shape[0] != 2:
        ei = ei.T
    ets = z["edge_timestamp"].astype(np.float64)
    n = len(y)
    first = np.full(n, np.inf)
    np.minimum.at(first, ei[0], ets)
    np.minimum.at(first, ei[1], ets)
    keep = np.isfinite(first)                                    # isolated nodes have no arrival time
    if unlabeled == "context":
        y[y > 1] = -1                                            # background nodes -> unlabelled context nodes
    elif unlabeled == "drop":
        keep &= y <= 1
    ei, (x, y, first) = _induced(keep, ei, x, y, first)
    print(f"[dgraphfin] kept {len(y)} nodes ({int((y >= 0).sum())} labelled; background -> {unlabeled}), "
          f"{ei.shape[1]} edges, classes={np.unique(y[y >= 0])}")
    return RawGraph(x, y, ei, first)


# ---- DBLP / Tmall (SpikeNet / SiGNN layout, and DyGC's dense .npz) -------------------------------------------------
def _read_table(path, ncol):
    """whitespace- or comma-separated text table, first `ncol` columns, as strings (header line skipped)."""
    import pandas as pd
    try:
        df = pd.read_csv(path, sep=r"\s+", header=None, usecols=range(ncol), dtype=str)
        if df.iloc[:, ncol - 1].isna().any() or df.iloc[:, 0].str.contains(",").any():
            raise ValueError
    except Exception:
        df = pd.read_csv(path, sep=",", header=None, usecols=range(ncol), dtype=str, skipinitialspace=True)
    if not str(df.iloc[0, 0]).lstrip("-").isdigit():
        df = df.iloc[1:]
    return df


def _time_values(col):
    """timestamps as float; non-numeric (e.g. dates) -> rank of the sorted distinct values."""
    import pandas as pd
    v = pd.to_numeric(col, errors="coerce")
    if v.isna().any():
        u, inv = np.unique(col.values.astype(str), return_inverse=True)
        return inv.astype(np.float64)
    return v.values.astype(np.float64)


def _node_feats_at(X, node_ids, t_rank, n_times, mode):
    """X: [N,D] or [T_f,N,D] (memory-mapped ok). Row of every node at its arrival snapshot (or the last one).
    t_rank = rank of the node's arrival time among the n_times distinct raw times. If the file was built on
    snapshots that merge every k raw times (SpikeNet: DBLP k=1 -> 27, Tmall k=10 -> 19), snapshot = rank // k."""
    if X.ndim == 2:
        return np.asarray(X[node_ids], dtype=np.float32)
    Tf = X.shape[0]
    # largest merge factor k with ceil(n_times / k) == Tf (largest -> never a later snapshot than the real one)
    k = next((kk for kk in range(n_times, 0, -1) if -(-n_times // kk) == Tf), None)
    if k is not None:
        ti = t_rank // k
        if k > 1:
            print(f"  [feat] feature file has {Tf} snapshots = {n_times} raw times merged by {k}")
    else:
        ti = np.minimum(t_rank * Tf // max(n_times, 1), Tf - 1)
        print(f"  [feat] WARNING feature file has {Tf} snapshots for {n_times} raw times -> proportional mapping")
    if mode == "last":
        ti = np.full(len(node_ids), Tf - 1)
    out = np.empty((len(node_ids), X.shape[2]), np.float32)
    for kk in np.unique(ti):                                          # one snapshot at a time (memory-friendly)
        sel = np.nonzero(ti == kk)[0]
        o = np.argsort(node_ids[sel])
        out[sel[o]] = X[kk][node_ids[sel[o]]]
    return out


def load_temporal_edgelist(path, name, unlabeled="context", feat_mode="arrival"):
    """SpikeNet / SiGNN layout:  <path>/<name>.txt  (src dst time),  <path>/node2label.txt  (node label),
    optional <path>/<name>.npy  (features [N,D] or [T,N,D]).  Node arrival = first incident edge time.
    Nodes without a label: context (default, kept as unlabelled nodes) | drop | class (one extra class)."""
    f = lambda n: os.path.join(path, n)
    ef = next((f(n) for n in (f"{name}.txt", f"{name}.csv", "edges.txt") if os.path.exists(f(n))), None)
    if ef is None:
        raise FileNotFoundError(f"[{name}] no edge file {name}.txt in {path} (run_settings.py downloads DBLP / Tmall)")
    e = _read_table(ef, 3)
    src, dst = e.iloc[:, 0].astype(np.int64).values, e.iloc[:, 1].astype(np.int64).values
    et = _time_values(e.iloc[:, 2])
    lab = _read_table(f("node2label.txt"), 2)
    lnode = lab.iloc[:, 0].astype(np.int64).values
    _, lcls = np.unique(lab.iloc[:, 1].values.astype(str), return_inverse=True)
    N = int(max(src.max(), dst.max(), lnode.max())) + 1
    y = np.full(N, -1, np.int64)
    y[lnode] = lcls
    first = np.full(N, np.inf)
    np.minimum.at(first, src, et)
    np.minimum.at(first, dst, et)
    n_raw_times = len(np.unique(et))
    keep = np.isfinite(first)                                         # nodes that never appear in an edge: no time
    n_unl = int((keep & (y < 0)).sum())
    if unlabeled == "class":
        y[y < 0] = lcls.max() + 1
    elif unlabeled == "drop":
        keep &= y >= 0                                                # NB: on bipartite Tmall this removes ALL edges
    # "context": y stays -1 -> unlabelled context nodes
    ei = np.stack([src, dst])
    ids = np.nonzero(keep)[0]
    x = None
    xf = f(f"{name}.npy")
    if os.path.exists(xf):
        X = np.load(xf, mmap_mode="r")
        if X.shape[-2 if X.ndim == 3 else 0] != N:
            print(f"  [feat] WARNING {xf} has {X.shape[-2 if X.ndim == 3 else 0]} node rows, edge/label ids need {N} "
                  f"-> features ignored (use --feat_mode fuse)")
        else:
            t_rank = np.searchsorted(np.unique(et), first[ids])           # rank of each node's arrival time
            x = _node_feats_at(X, ids, t_rank, n_raw_times, feat_mode)
    else:
        print(f"  [feat] {xf} not found -> no node features (feat_mode fuse will be used)")
    ei, (y, first) = _induced(keep, ei, y, first)
    print(f"[{name}] kept {len(y)} nodes ({int((y >= 0).sum())} labelled; {n_unl} unlabelled -> {unlabeled}), "
          f"{ei.shape[1]} edge rows, {len(np.unique(y[y >= 0]))} classes, {n_raw_times} raw time steps, features "
          f"{'none' if x is None else x.shape[1]}")
    if ei.shape[1] == 0:
        raise ValueError(f"[{name}] no edges left - with --unlabeled drop a bipartite graph (Tmall) loses every edge")
    return RawGraph(x, y, ei, first)


def load_dygc_npz(path, feat_mode="arrival"):
    """DyGC / STAR dense format: attmats [N,T,D], labels [N,C] one-hot, adjs [T,N,N].
    Node arrival = first snapshot in which it has an edge (always-isolated nodes arrive at snapshot 0)."""
    z = np.load(path, allow_pickle=True)
    adjs = z["adjs"]
    T0, N = adjs.shape[0], adjs.shape[1]
    first = np.full(N, np.inf)
    edges = set()
    for t in range(T0):
        r, c = np.nonzero(np.asarray(adjs[t]))
        first[r] = np.minimum(first[r], t)
        first[c] = np.minimum(first[c], t)
        k = np.minimum(r, c).astype(np.int64) * N + np.maximum(r, c)
        edges.update(k[r != c].tolist())
    first[~np.isfinite(first)] = 0
    k = np.fromiter(edges, np.int64)
    ei = np.stack([k // N, k % N])
    lab = z["labels"]
    y = lab.argmax(1).astype(np.int64) if lab.ndim == 2 else lab.astype(np.int64)
    A = z["attmats"]                                                  # [N,T,D]
    ti = np.full(N, T0 - 1) if feat_mode == "last" else first.astype(np.int64)
    x = A[np.arange(N), np.minimum(ti, A.shape[1] - 1)].astype(np.float32)
    print(f"[dygc-npz] {N} nodes, {ei.shape[1]} undirected edges (union over {T0} snapshots), "
          f"{len(np.unique(y))} classes, {x.shape[1]} features")
    return RawGraph(x, y, ei, first)


def load_synth(a):
    """Evolving SBM: node i has time t_i~U(0,1); class prior drifts linearly; class means rotate with time;
    each new node links to ~m earlier nodes, same class w.p. p_in (homophily)."""
    rng = np.random.RandomState(a.seed)
    N, C, d = a.synth_n, a.synth_C, a.synth_d
    t = np.sort(rng.rand(N))
    p0, p1 = rng.dirichlet(np.ones(C) * 2), rng.dirichlet(np.ones(C) * 2)
    y = np.array([rng.choice(C, p=(1 - ti) * p0 + ti * p1) for ti in t])
    mu0, mu1 = rng.randn(C, d), rng.randn(C, d)
    x = np.stack([(1 - ti * a.synth_drift) * mu0[c] + ti * a.synth_drift * mu1[c] for ti, c in zip(t, y)])
    x = (x + rng.randn(N, d)).astype(np.float32)
    src, dst = [], []
    by = [[] for _ in range(C)]
    allp = []
    for i in range(N):
        if i > 0:
            for _ in range(3):
                same = by[y[i]]
                j = rng.choice(same) if (same and rng.rand() < 0.8) else rng.randint(i)
                src.append(i); dst.append(j)
        by[y[i]].append(i)
    ei = np.array([src, dst], dtype=np.int64)
    perm = rng.permutation(N)                                    # shuffle ids; time array carries the order
    inv = np.empty(N, np.int64)
    inv[perm] = np.arange(N)
    return RawGraph(x[perm], y[perm], inv[ei], t[perm])

def load_graph(args) -> RawGraph:
    """all datasets; then the optional time post-processing (--merge_time, --n_snapshots, --snapshot_time)."""
    name, unl = args.dataset.lower(), args.unlabeled
    if name == "elliptic":
        raw = load_elliptic(args.custom_path or os.path.join(args.data_root, "elliptic"), unl)
    elif name == "dgraphfin":
        raw = load_dgraphfin(args.custom_path or os.path.join(args.data_root, "dgraphfin.npz"), unl)
    elif name == "synth-dsbm":
        raw = load_synth(args)
    elif name in ("dblp", "tmall"):
        p = args.custom_path or os.path.join(args.data_root, name)
        raw = load_dygc_npz(p, args.feat_time) if p.endswith(".npz") else load_temporal_edgelist(p, name, unl, args.feat_time)
    else:
        raw = _load_graph_base(args)
    if args.merge_time > 1 and raw.time is not None:
        r = np.unique(raw.time, return_inverse=True)[1]
        raw.time = (r // args.merge_time).astype(np.float64)
        print(f"[merge_time] {r.max() + 1} distinct times merged into {len(np.unique(raw.time))} (k={args.merge_time})")
    if args.n_snapshots > 0 and raw.time is not None:
        r = np.unique(raw.time, return_inverse=True)[1]
        n = r.max() + 1
        S_ = min(args.n_snapshots, n)
        raw.time = (r * S_ // n).astype(np.float64)                       # contiguous groups, sizes differ by <= 1
        print(f"[n_snapshots] {n} distinct times grouped into {S_} snapshots")
    if args.snapshot_time:
        if raw.time is None:
            raise ValueError("--snapshot_time needs a dataset with node times")
        args.T = len(np.unique(raw.time))
        args.arrival = "snapshot"
        print(f"[snapshot_time] T set to {args.T} natural snapshots")
    return raw


def stratified_split(y, val_frac, test_frac, rng):
    val, test = np.zeros(len(y), bool), np.zeros(len(y), bool)
    for c in np.unique(y[y >= 0]):                          # label -1 = unlabelled context node: never val/test
        idx = np.nonzero(y == c)[0]
        rng.shuffle(idx)
        nv, nt = int(round(val_frac * len(idx))), int(round(test_frac * len(idx)))
        val[idx[:nv]] = True
        test[idx[nv:nv + nt]] = True
    return val, test


# =============================================================================
# 2. STREAM CONSTRUCTION (arrival times, node reordering, edge prefixes)
# =============================================================================
@dataclass
class Stream:
    N: int
    T: int
    C: int
    x: Optional[torch.Tensor]
    y: np.ndarray
    pool: np.ndarray           # nodes whose label may ever be revealed
    val: np.ndarray
    test: np.ndarray
    arrival: np.ndarray        # sorted ascending
    n_t: np.ndarray            # n_t[t] = #nodes with arrival <= t   (n_t[0] = 0)
    m_t: np.ndarray            # m_t[t] = #undirected edges inside the first n_t nodes
    e_lo: torch.Tensor
    e_hi: torch.Tensor
    orig_id: np.ndarray


def assign_arrival(y, T, mode, tm, rng):
    N, C = len(y), int(y.max()) + 1
    t = np.zeros(N, np.int64)
    if mode == "snapshot":                                  # one natural snapshot of the dataset = one stream step
        return (np.unique(tm, return_inverse=True)[1] + 1).astype(np.int64)
    if mode == "temporal":
        if tm is None:
            raise ValueError("--arrival temporal needs node timestamps")
        order = np.lexsort((rng.rand(N), tm))
        rank = np.empty(N, np.int64)
        rank[order] = np.arange(N)
        return rank * T // N + 1
    for c in range(C):
        idx = np.nonzero(y == c)[0]
        if mode == "strat_random":
            rng.shuffle(idx)
        elif mode == "strat_temporal":
            if tm is None:
                raise ValueError("--arrival strat_temporal needs node timestamps")
            idx = idx[np.lexsort((rng.rand(len(idx)), tm[idx]))]
        else:
            raise ValueError(mode)
        n_c = len(idx)
        pos = (np.arange(n_c) + rng.rand()) * T / n_c       # spread class c evenly over 1..T
        t[idx] = np.minimum(np.floor(pos).astype(np.int64), T - 1) + 1
    ctxn = np.nonzero(y < 0)[0]                             # unlabelled context nodes: by time if known, else random
    if ctxn.size:
        if tm is not None:
            o = ctxn[np.lexsort((rng.rand(ctxn.size), tm[ctxn]))]
            t[o] = np.arange(ctxn.size) * T // ctxn.size + 1
        else:
            t[ctxn] = rng.randint(1, T + 1, ctxn.size)
    return t


def build_stream(raw: RawGraph, args) -> Stream:
    rng = np.random.RandomState(args.seed)
    y = np.full(len(raw.y), -1, np.int64)                    # -1 = unlabelled context node (kept in the graph)
    known = raw.y >= 0
    y[known] = np.unique(raw.y[known], return_inverse=True)[1]
    N, C, T = len(y), int(y.max()) + 1, args.T
    if (~known).any():
        print(f"{int((~known).sum())} unlabelled context nodes (in the graph, never labelled / evaluated)")
    if raw.val_mask is not None and raw.test_mask is not None:
        val, test = raw.val_mask, raw.test_mask
    else:
        val, test = stratified_split(y, args.val_frac, args.test_frac, rng)
    val, test = val & known, test & known
    pool = ~(val | test) & known
    t_node = assign_arrival(y, T, args.arrival, raw.time, rng)
    order = np.lexsort((rng.rand(N), t_node))               # arrival order (old ids)
    inv = np.empty(N, np.int64)
    inv[order] = np.arange(N)
    # undirected, deduplicated edges in the new ids; edge appears when its later endpoint appears
    ei = inv[raw.edge_index]
    ei = ei[:, ei[0] != ei[1]]
    lo, hi = ei.min(0), ei.max(0)
    key = np.unique(lo * N + hi)
    lo, hi = key // N, key % N
    o = np.argsort(hi, kind="stable")
    lo, hi = lo[o], hi[o]
    arrival = t_node[order]
    n_t = np.searchsorted(arrival, np.arange(T + 1), side="right")
    m_t = np.searchsorted(hi, n_t, side="left")
    x = None
    if raw.x is not None:
        x = raw.x.astype(np.float32)
        if args.feat_mode == "raw" and args.dataset.lower() in ("cora", "citeseer", "pubmed"):
            x = x / np.maximum(x.sum(1, keepdims=True), 1e-12)          # GECC: L1 row-norm
        else:                                                           # z-score (label-free)
            x = (x - x.mean(0)) / (x.std(0) + 1e-8)
        x = torch.from_numpy(x[order])
    return Stream(N, T, C, x, y[order], pool[order], val[order], test[order], arrival, n_t, m_t,
                  torch.from_numpy(lo), torch.from_numpy(hi), order)


# =============================================================================
# 3. GRAPH OPS
# =============================================================================
class GraphView:
    """Induced graph G_t on nodes [0:n). lo/hi: undirected edges (long, on device)."""

    def __init__(self, lo, hi, n):
        self.lo, self.hi, self.n, self.m, self.dev = lo, hi, n, lo.numel(), lo.device
        self._c = {}

    @property
    def deg(self):
        if "deg" not in self._c:
            d = torch.zeros(self.n, device=self.dev)
            if self.m:
                one = torch.ones(self.m, device=self.dev)
                d.index_add_(0, self.lo, one)
                d.index_add_(0, self.hi, one)
            self._c["deg"] = d
        return self._c["deg"]

    @property
    def A_hat(self):  # D^-1/2 (A+I) D^-1/2
        if "A_hat" not in self._c:
            ar = torch.arange(self.n, device=self.dev)
            row, col = torch.cat([self.lo, self.hi, ar]), torch.cat([self.hi, self.lo, ar])
            dinv = (self.deg + 1).pow(-0.5)
            self._c["A_hat"] = torch.sparse_coo_tensor(torch.stack([row, col]), dinv[row] * dinv[col],
                                                       (self.n, self.n)).coalesce()
        return self._c["A_hat"]

    def spmm_raw(self, S):  # A @ S  (no self loops)
        if self.m == 0:
            return torch.zeros_like(S)
        if "A_raw" not in self._c:
            row, col = torch.cat([self.lo, self.hi]), torch.cat([self.hi, self.lo])
            self._c["A_raw"] = torch.sparse_coo_tensor(torch.stack([row, col]), torch.ones(row.numel(), device=self.dev),
                                                       (self.n, self.n)).coalesce()
        return torch.sparse.mm(self._c["A_raw"], S)

    @property
    def csr(self):
        if "csr" not in self._c:
            row, col = torch.cat([self.lo, self.hi]), torch.cat([self.hi, self.lo])
            o = torch.argsort(row)
            row, col = row[o], col[o]
            rowptr = torch.zeros(self.n + 1, dtype=torch.long, device=self.dev)
            rowptr[1:] = torch.cumsum(torch.bincount(row, minlength=self.n), 0)
            self._c["csr"] = (rowptr, col)
        return self._c["csr"]


def gecc_aggregate(A_hat, H, alpha, beta, gamma, depth):
    """GECC pre-aggregation: gamma*H + alpha*A H + beta*A^2 H (+0.5 * deeper hops)."""
    w = [gamma, alpha, beta] + [0.5] * max(depth - 2, 0)
    hops = [H]
    for _ in range(depth):
        hops.append(torch.sparse.mm(A_hat, hops[-1]))
    out = torch.zeros_like(H)
    for wi, h in zip(w, hops):
        out.add_(h, alpha=wi)
    return out


@torch.no_grad()
def knn_graph_tiled(Z, k, budget=2.5e7):
    """Exact kNN using two-dimensional tiling to cap peak similarity-matrix memory.

    `budget` is the approximate maximum number of pairwise similarity values in one
    tile (not bytes). Every row/column tile is processed, and running top-k
    candidates are merged, so this keeps the exact all-candidates kNN method.
    Runtime remains O(n^2 d); only peak memory is reduced.
    """
    n = Z.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return None, None

    Zn = F.normalize(Z, dim=1)

    # Bound each temporary similarity tile by `budget` elements. Choosing a
    # roughly square tile avoids constructing [row_chunk, n] matrices.
    tile_target = max(1, int(budget))
    row_chunk = min(n, max(1, int(math.sqrt(tile_target))))
    col_chunk = min(n, max(1, tile_target // row_chunk))

    idx = torch.empty(n, k, dtype=torch.long, device=Z.device)
    sim = torch.empty(n, k, dtype=Zn.dtype, device=Z.device)

    for rs in range(0, n, row_chunk):
        re = min(rs + row_chunk, n)
        Zr = Zn[rs:re]
        nr = re - rs

        # Best candidates accumulated from the column tiles processed so far.
        best_v = torch.full((nr, k), -float("inf"), dtype=Zn.dtype, device=Z.device)
        best_i = torch.zeros((nr, k), dtype=torch.long, device=Z.device)
        row_ids = torch.arange(rs, re, device=Z.device)

        for cs in range(0, n, col_chunk):
            ce = min(cs + col_chunk, n)
            S = Zr @ Zn[cs:ce].T

            # Exclude self-similarity wherever the row and column tiles overlap.
            diag_start, diag_end = max(rs, cs), min(re, ce)
            if diag_start < diag_end:
                diag_ids = torch.arange(diag_start, diag_end, device=Z.device)
                S[diag_ids - rs, diag_ids - cs] = -2.0

            local_k = min(k, ce - cs)
            v, i = S.topk(local_k, dim=1)
            i = i + cs  # convert tile-local indices to global node indices

            # A global top-k can only contain candidates among the previous
            # top-k and this tile's top-k, so merging these is exact.
            merged_v = torch.cat((best_v, v), dim=1)
            merged_i = torch.cat((best_i, i), dim=1)
            best_v, take = merged_v.topk(k, dim=1)
            best_i = merged_i.gather(1, take)

        idx[rs:re] = best_i
        sim[rs:re] = best_v

    return idx, sim.clamp_min(0)


@torch.no_grad()
def knn_graph_chunked(Z, k, budget=2.5e7):
    n = Z.shape[0]
    k = min(k, n - 1)
    if k <= 0:
        return None, None
    Zn = F.normalize(Z, dim=1)
    chunk = max(128, int(budget // n))
    idx = torch.empty(n, k, dtype=torch.long, device=Z.device)
    sim = torch.empty(n, k, device=Z.device)
    for s in range(0, n, chunk):
        S = Zn[s:s + chunk] @ Zn.T
        r = torch.arange(S.shape[0], device=Z.device)
        S[r, r + s] = -2.0                                  # drop self
        v, i = S.topk(k, dim=1)
        idx[s:s + chunk], sim[s:s + chunk] = i, v
    return idx, sim.clamp_min(0)


_KNN_IMPL = {"impl": "tiled"}          # set from --knn_impl in run()


def knn_graph(Z, k, budget=2.5e7):
    """exact kNN graph; tiled (stream_dygc_tiled.py, bounded memory) or the original row-chunked version."""
    return (knn_graph_tiled if _KNN_IMPL["impl"] == "tiled" else knn_graph_chunked)(Z, k, budget)


class KNNCache:
    def __init__(self):
        self.version, self.n, self.idx, self.w = -1, -1, None, None

    def get(self, Z, version, k):
        if version != self.version or Z.shape[0] != self.n:
            self.idx, self.w = knn_graph(Z, k)
            self.version, self.n = version, Z.shape[0]
        return self.idx, self.w


# =============================================================================
# 4. FEATURE GENERATION  (raw | FUSE | raw+FUSE)
# =============================================================================
@torch.no_grad()
def walk_pairs(gv, src, is_lab, num_walks, walk_len):
    """Vectorised random walks from `src`; returns (pos_in_src, labelled_node, count) of labelled hits."""
    rowptr, col = gv.csr
    if col.numel() == 0:
        return None
    deg = rowptr[1:] - rowptr[:-1]
    pos = torch.arange(src.numel(), device=src.device).repeat_interleave(num_walks)
    cur = src.repeat_interleave(num_walks)
    hp, hd = [], []
    for _ in range(walk_len - 1):
        d = deg[cur]
        ok = d > 0
        r = (torch.rand(cur.shape, device=cur.device) * d).long()
        nxt = col[(rowptr[cur] + r).clamp(max=col.numel() - 1)]
        cur = torch.where(ok, nxt, cur)
        hit = is_lab[cur] & ok
        hp.append(pos[hit])
        hd.append(cur[hit])
    hp, hd = torch.cat(hp), torch.cat(hd)
    if hp.numel() == 0:
        return None
    u, cnt = torch.unique(hp * gv.n + hd, return_counts=True)
    return u // gv.n, u % gv.n, cnt.float()


class IncrementalFuse:
    """Vectorised, anchor-frozen FUSE (semi-supervised modularity embedding).

    * S is stored 'scaled' (rows ~ unit RMS) so rows from different steps are comparable.
    * old rows are FROZEN anchors -> no rotation of the embedding space across steps (so centroids
      can be re-used); only the 'dirty' rows are re-optimised: new nodes, unlabeled old neighbours of
      new nodes, and (after a reveal) newly labelled nodes + their unlabeled neighbours.
    * gradient = modularity - lam_sup*(S_i - class mean) - lam_semi*(S_i - attention-weighted mean of
      labelled nodes hit by random walks), exactly the three terms of FUSE_Code.py, but vectorised
      (no per-node Python loops) and with the attention recomputed every iteration (cosine / tau)."""

    def __init__(self, k, C, args, dev):
        self.k, self.C, self.a, self.dev, self.S = k, C, args, dev, None

    def on_arrival(self, gv, n_prev, lab_idx, lab_y):
        n, dev = gv.n, self.dev
        new = torch.arange(n_prev, n, device=dev)
        S_new = torch.randn(n - n_prev, self.k, device=dev)
        self.S = S_new if self.S is None else torch.cat([self.S, S_new], 0)
        is_lab = torch.zeros(n, dtype=torch.bool, device=dev)
        is_lab[lab_idx] = True
        deg = gv.deg
        upd = deg > 0
        upd[:n_prev] = False
        if upd.any():                                        # neighbour-mean init (3 rounds)
            for _ in range(3):
                nb = gv.spmm_raw(self.S) / deg.clamp_min(1)[:, None]
                self.S[upd] = nb[upd]
            if n_prev > 0:
                tgt = self.S[:n_prev].norm(dim=1).mean()
                self.S[new] *= tgt / self.S[new].norm(dim=1).mean().clamp_min(1e-8)
        sel = gv.hi >= n_prev
        nb_old = gv.lo[sel]
        nb_old = torch.unique(nb_old[nb_old < n_prev])
        nb_old = nb_old[~is_lab[nb_old]]
        active = torch.cat([new, nb_old])
        self._opt(gv, lab_idx, lab_y, active, self.a.fuse_iters_first if n_prev == 0 else self.a.fuse_iters)

    def on_labels(self, gv, new_lab, lab_idx, lab_y):
        if new_lab.numel() == 0:
            return
        n, dev = gv.n, self.dev
        is_new = torch.zeros(n, dtype=torch.bool, device=dev)
        is_new[new_lab] = True
        is_lab = torch.zeros(n, dtype=torch.bool, device=dev)
        is_lab[lab_idx] = True
        m1, m2 = is_new[gv.lo], is_new[gv.hi]
        nbrs = torch.cat([gv.hi[m1], gv.lo[m2]])
        nbrs = torch.unique(nbrs[~is_lab[nbrs]])
        self._opt(gv, lab_idx, lab_y, torch.cat([new_lab, nbrs]), self.a.fuse_iters_labels)

    @torch.no_grad()
    def _opt(self, gv, lab_idx, lab_y, active, iters):
        a, n, k, dev = self.a, gv.n, self.k, self.dev
        if active.numel() == 0 or iters <= 0:
            return
        S = self.S
        is_lab = torch.zeros(n, dtype=torch.bool, device=dev)
        is_lab[lab_idx] = True
        y_full = torch.full((n,), -1, dtype=torch.long, device=dev)
        y_full[lab_idx] = lab_y
        al = is_lab[active]
        act_lab, act_unl = active[al], active[~al]
        pos_lab, pos_unl = al.nonzero().squeeze(1), (~al).nonzero().squeeze(1)
        pairs = None
        if act_unl.numel() and lab_idx.numel():
            pairs = walk_pairs(gv, act_unl, is_lab, a.fuse_walks, a.fuse_walk_len)
        anchor = torch.ones(n, dtype=torch.bool, device=dev)
        anchor[active] = False
        tgt = S[anchor].norm(dim=1).mean() if anchor.any() else S[active].norm(dim=1).mean()
        sqn, m2, deg = math.sqrt(n), max(2.0 * gv.m, 1.0), gv.deg
        cnt = torch.bincount(lab_y, minlength=self.C).clamp_min(1).float()[:, None] if lab_idx.numel() else None
        for _ in range(iters):
            Sx = S / sqn                                        # 'orthonormal-scale' coordinates
            tot = (gv.spmm_raw(Sx)[active] - (deg[active] / m2)[:, None] * Sx.sum(0, keepdim=True)) / m2
            tot = tot * a.fuse_mod_w
            if lab_idx.numel() and act_lab.numel():
                mu = torch.zeros(self.C, k, device=dev).index_add_(0, lab_y, Sx[lab_idx]) / cnt
                tot[pos_lab] -= a.fuse_lam_sup * (Sx[act_lab] - mu[y_full[act_lab]])
            if pairs is not None:
                p, d, c = pairs
                cos = F.cosine_similarity(Sx[act_unl[p]], Sx[d], dim=1)
                e = torch.exp(c.log() + cos / a.fuse_attn_tau)
                den = torch.zeros(act_unl.numel(), device=dev).index_add_(0, p, e)
                att = e / den[p]
                tg = torch.zeros(act_unl.numel(), k, device=dev).index_add_(0, p, att[:, None] * Sx[d])
                has = (den > 0).float()[:, None]
                tot[pos_unl] -= a.fuse_lam_semi * (Sx[act_unl] - tg) * has
            new_rows = (Sx[active] + a.fuse_eta * tot) * sqn
            new_rows *= tgt / new_rows.norm(dim=1).mean().clamp_min(1e-8)   # keep global scale of anchors
            S[active] = new_rows
        self.S = S


class FeatureGenerator:
    def __init__(self, st: Stream, args, C, dev):
        self.mode, self.a, self.dev = args.feat_mode, args, dev
        self.X = st.x.to(dev) if st.x is not None else None
        self.fuse = IncrementalFuse(args.fuse_dim, C, args, dev) if self.mode in ("fuse", "both") else None
        self.changes_after_labels = self.fuse is not None

    def _compose(self, n):
        if self.mode == "raw":
            return self.X[:n]
        S = self.fuse.S[:n]
        return S if self.mode == "fuse" else torch.cat([self.X[:n], self.a.fuse_weight * S], 1)

    def arrival(self, gv, n_prev, lab_idx, lab_y):
        if self.fuse is not None:
            self.fuse.on_arrival(gv, n_prev, lab_idx, lab_y)
        return self._compose(gv.n)

    def after_labels(self, gv, new_lab, lab_idx, lab_y):
        if self.fuse is not None:
            self.fuse.on_labels(gv, new_lab, lab_idx, lab_y)
        return self._compose(gv.n)


# =============================================================================
# 5. PSEUDO-LABELLERS / EXPERTS
# =============================================================================
@torch.no_grad()
def label_propagation(A_hat, lab_idx, lab_y, C, alpha, iters, eps):
    """Zhou-style spreading with additive shrinkage: nodes the labels barely reach get ~uniform P
    instead of a confident-looking normalisation of ~0 mass."""
    n = A_hat.shape[0]
    Y0 = torch.zeros(n, C, device=A_hat.device)
    Y0[lab_idx, lab_y] = 1
    Fm = Y0.clone()
    for _ in range(iters):
        Fm = alpha * torch.sparse.mm(A_hat, Fm) + Y0
    P = (Fm + eps / C) / (Fm.sum(1, keepdim=True) + eps)
    P[lab_idx] = Y0[lab_idx]
    return P


@torch.no_grad()
def laplacian_shot(Z, lab_idx, lab_y, C, knn_idx, knn_w, lam, tau, iters):
    """LaplacianShot (Ziko et al. 2020), node version: unary = distance to labelled class prototypes,
    pairwise = kNN-graph Laplacian term, bound-optimisation updates y_i <- softmax(-d_i/tau + lam*sum_j w_ij y_j)."""
    n = Z.shape[0]
    Zn = F.normalize(Z, dim=1)
    cnt = torch.bincount(lab_y, minlength=C).float()
    pr = torch.zeros(C, Z.shape[1], device=Z.device).index_add_(0, lab_y, Zn[lab_idx])
    pr = F.normalize(pr / cnt.clamp_min(1)[:, None], dim=1)
    unary = -(2 - 2 * Zn @ pr.T) / tau
    unary[:, cnt == 0] = -1e4
    oh = F.one_hot(lab_y, C).float()
    Y = F.softmax(unary, 1)
    Y[lab_idx] = oh
    if knn_idx is not None:
        k = knn_idx.shape[1]
        rows = torch.arange(n, device=Z.device).repeat_interleave(k)
        vals = (knn_w / knn_w.sum(1, keepdim=True).clamp_min(1e-8)).reshape(-1)
        W = torch.sparse_coo_tensor(torch.stack([rows, knn_idx.reshape(-1)]), vals, (n, n)).coalesce()
        for _ in range(iters):
            Y = F.softmax(unary + lam * torch.sparse.mm(W, Y), 1)
            Y[lab_idx] = oh
    return Y


@torch.no_grad()
def proto_expert(agg, cg, C, tau_p, chunk=20000):
    """Mass-weighted kernel classifier over the synthetic nodes of G~_{t-1} (same space as agg)."""
    n = agg.shape[0]
    pfeat, plab, pmass = cg.proto if cg.proto is not None else (cg.feat, cg.labels, cg.mass)
    sub = agg[torch.randperm(n, device=agg.device)[:2048]]
    s = torch.cdist(sub, pfeat).pow(2).min(1).values.mean().clamp_min(1e-8)
    logm = pmass.clamp_min(1e-6).log()
    cols = [(plab == c).nonzero().squeeze(1) for c in range(C)]
    out = torch.empty(n, C, device=agg.device)
    # rows are independent: cap each (chunk x n_proto) block at 2**26 floats (256 MB) so that many prototypes
    # (budget 0.025 on ogbn-products: ~40k) do not OOM a T4; the result does not depend on the chunk size
    chunk = max(256, min(chunk, (1 << 26) // max(1, pfeat.shape[0])))
    for st in range(0, n, chunk):
        logit = -torch.cdist(agg[st:st + chunk], pfeat).pow(2) / (s * tau_p) + logm[None]
        sc = torch.full((logit.shape[0], C), -1e4, device=agg.device)
        for c in range(C):
            if cols[c].numel():
                sc[:, c] = torch.logsumexp(logit[:, cols[c]], 1)
        out[st:st + chunk] = F.softmax(sc, 1)
    return out


# =============================================================================
# 6. CONDENSED GRAPH, GCN, CONDENSATION ALGORITHMS
# =============================================================================
@dataclass
class CondensedGraph:
    feat: torch.Tensor
    labels: torch.Tensor
    mass: torch.Tensor
    adj: Optional[torch.Tensor] = None     # None -> identity (as in GECC)
    meta: dict = field(default_factory=dict)
    # optional (Bonsai subgraph export). None -> GECC/DyGC behaviour (every row is a labelled training row)
    target: Optional[torch.Tensor] = None  # rows that carry a training label; other rows are context nodes
    proto: Optional[tuple] = None          # (feat, labels, mass) in the aggregated space for cond_proto


class GCN(nn.Module):
    def __init__(self, d, h, C, dropout=0.0, nlayers=2):
        super().__init__()
        dims = [d] + [h] * (nlayers - 1) + [C]
        self.lins = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(nlayers)])
        self.dropout, self.d = dropout, d

    def forward(self, x, adj):
        for i, lin in enumerate(self.lins):
            x = lin(x)
            if adj is not None:
                x = torch.sparse.mm(adj, x) if adj.is_sparse else adj @ x
            if i < len(self.lins) - 1:
                x = F.dropout(F.relu(x), self.dropout, self.training)
        return x


def train_gcn(model, x, adj, y, w, epochs, lr, wd, idx=None, select=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    best, state = -1.0, None
    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        if idx is not None:
            out = out[idx]
        l = F.cross_entropy(out, y, reduction="none")
        loss = (l * w).sum() / w.sum() if w is not None else l.mean()
        loss.backward()
        opt.step()
        if select is not None:
            model.eval()
            with torch.no_grad():
                acc = select(model)
            if acc > best:
                best, state = acc, {k: v.clone() for k, v in model.state_dict().items()}
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    return best


class CondExpert:
    """GCN trained on G~_{t-1} (warm-started across steps), applied to the induced graph G_t."""

    def __init__(self, args, C, dev):
        self.a, self.C, self.dev, self.model = args, C, dev, None

    def fit(self, cg):
        a, d = self.a, cg.feat.shape[1]
        ep = a.cond_epochs_warm
        if self.model is None or self.model.d != d:
            self.model, ep = GCN(d, a.hidden, self.C).to(self.dev), a.cond_epochs
        idx = cg.target                                     # None -> all rows (GECC / DyGC)
        y = cg.labels if idx is None else cg.labels[idx]
        w = (cg.mass if idx is None else cg.mass[idx]) if a.mass_weighted else None
        train_gcn(self.model, cg.feat, cg.adj, y, w, ep, a.lr, a.wd, idx=idx)

    @torch.no_grad()
    def predict(self, H, A_hat):
        self.model.eval()
        return F.softmax(self.model(H, A_hat), 1)


# ---- weighted, balanced K-means / fuzzy C-means (GECC clustering, GPU, chunked) ----
def _sqd(X, Cx):
    return (X.pow(2).sum(1, keepdim=True) - 2 * X @ Cx.T + Cx.pow(2).sum(1)[None]).clamp_min(0)


def _assign(X, Cx, chunk=50000):
    # rows are independent: cap each (chunk x k) distance block at 2**26 floats (256 MB; _sqd makes ~3 such
    # temporaries) so that many clusters (budget 0.025 on ogbn-products: ~20k) do not OOM a T4
    chunk = max(256, min(chunk, (1 << 26) // max(1, Cx.shape[0])))
    a = torch.empty(X.shape[0], dtype=torch.long, device=X.device)
    md = torch.empty(X.shape[0], device=X.device)
    for s in range(0, X.shape[0], chunk):
        v, i = _sqd(X[s:s + chunk], Cx).min(1)
        a[s:s + chunk], md[s:s + chunk] = i, v
    return a, md


def kmeanspp(X, w, k, seeds=None):
    N = X.shape[0]
    chosen = [] if seeds is None else [s[None] for s in seeds]
    if chosen:
        mind = _assign(X, torch.cat(chosen))[1]          # chunked (same values; no |X| x k matrix)
    else:
        j = torch.multinomial(w, 1).item()
        chosen.append(X[j:j + 1])
        mind = (X - X[j]).pow(2).sum(1)
    while len(chosen) < k:
        p = w * mind
        j = torch.multinomial(p if p.sum() > 1e-12 else w, 1).item()
        chosen.append(X[j:j + 1])
        mind = torch.minimum(mind, (X - X[j]).pow(2).sum(1))
    return torch.cat(chosen)


def _lloyd(X, w, Cx, iters, tol=1e-4):
    k, d = Cx.shape
    for _ in range(iters):
        a, md = _assign(X, Cx)
        mass = torch.zeros(k, device=X.device).index_add_(0, a, w)
        new = torch.zeros(k, d, device=X.device).index_add_(0, a, X * w[:, None]) / mass.clamp_min(1e-12)[:, None]
        emp = mass <= 1e-12
        if emp.any():                                       # re-seed empty clusters at worst-fit points
            far = (w * md).topk(int(emp.sum())).indices
            new[emp] = X[far]
        shift = (new - Cx).norm()
        Cx = new
        if shift < tol * (Cx.norm() + 1e-12):
            break
    a, md = _assign(X, Cx)
    return Cx, torch.zeros(k, device=X.device).index_add_(0, a, w), (w * md).sum()


def _fcm_u(d2, m):
    """fuzzy memberships u_ij = 1 / sum_k (d_ij / d_ik)^(1/(m-1)), computed relative to each row's smallest
    distance: d2^(-1/(m-1)) overflows float32 for m close to 1 (PubMed preset m=1.1 -> power -10) when a
    centre sits on a data point; the ratio form is the same formula and stays in [0, 1]."""
    r = d2 / d2.min(1, keepdim=True).values
    u = r.pow(-1.0 / (m - 1))
    return u / u.sum(1, keepdim=True)


def _fcm(X, w, Cx, iters, m, tol=1e-4):
    for _ in range(iters):
        u = _fcm_u(_sqd(X, Cx) + 1e-8, m)
        um = u.pow(m) * w[:, None]
        new = um.T @ X / um.sum(0).clamp_min(1e-12)[:, None]
        shift = (new - Cx).norm()
        Cx = new
        if shift < tol * (Cx.norm() + 1e-12):
            break
    d2 = _sqd(X, Cx) + 1e-8
    u = _fcm_u(d2, m)
    return Cx, (u * w[:, None]).sum(0), (u.pow(m) * w[:, None] * d2).sum()


def weighted_balanced_clustering(X, w, k, init=None, init_mass=None, iters=20, restarts=3, alpha=0.1, fuzz=1.0):
    """Restart selection objective  SSE/SST + alpha * CV^2(cluster mass)   (both terms scale-free, so
    balance_alpha has a stable meaning; the raw GECC objective mixes unnormalised SSE and size variance)."""
    W = w.sum()
    mu = (w[:, None] * X).sum(0) / W
    sst = (w * (X - mu).pow(2).sum(1)).sum().clamp_min(1e-12)
    best = None
    for r in range(max(restarts, 1)):
        if r == 0 and init is not None:
            seeds = init if init.shape[0] <= k else init[init_mass.topk(k).indices]
            C0 = kmeanspp(X, w, k, seeds=seeds)
        else:
            C0 = kmeanspp(X, w, k)
        Cx, mass, sse = _fcm(X, w, C0, iters, fuzz) if fuzz > 1.0 else _lloyd(X, w, C0, iters)
        bal = ((mass - W / k).pow(2).sum() / (k * (W / k) ** 2)).item()
        obj = sse.item() / sst.item() + alpha * bal
        if best is None or obj < best[0]:
            best = (obj, Cx, mass)
    return best[1], best[2]


def allocate_budget(total, mass, cap, loss_c, kappa, min_pc):
    """Per-class synthetic-node budget: proportional to class mass, re-weighted by (1+kappa*loss_c/mean loss)."""
    C = mass.shape[0]
    present = (mass > 0) & (cap > 0)
    score = mass.clone()
    if kappa > 0 and loss_c is not None:
        lc = torch.nan_to_num(loss_c, nan=float(torch.nanmean(loss_c)) if (~torch.isnan(loss_c)).any() else 1.0)
        score = score * (1 + kappa * lc / lc[present].mean().clamp_min(1e-8))
    score = score * present
    share = total * score / score.sum().clamp_min(1e-12)
    n = share.floor().long()
    n = torch.where(present, torch.maximum(n, torch.full_like(n, min_pc)), torch.zeros_like(n))
    n = torch.minimum(n, cap.long())
    diff = total - int(n.sum())
    frac = (share - share.floor()) * present
    while diff > 0:
        room = (n < cap.long()) & present
        if not room.any():
            break
        c = int((frac * room).argmax()) if (frac * room).max() > 0 else int((mass * room).argmax())
        n[c] += 1
        frac[c] = 0
        diff -= 1
    while diff < 0:
        c = int(torch.where(n > min_pc, n, torch.zeros_like(n)).argmax())
        if n[c] <= min_pc:
            break
        n[c] -= 1
        diff += 1
    return n


@dataclass
class CondenseContext:
    agg: torch.Tensor                 # [n,d] GECC-aggregated features of all seen nodes
    P: torch.Tensor                   # [n,C] final soft labels (revealed nodes are one-hot)
    lab_mask: torch.Tensor            # [n] bool, revealed
    tau: float                        # pseudo-label confidence threshold
    budget: int
    prev: Optional[CondensedGraph]
    cls_loss: Optional[torch.Tensor]  # [C] EMA of prequential per-class NLL
    extra_restarts: int
    C: int
    # optional, only used by graph-aware condensers (DyGC)
    H: Optional[torch.Tensor] = None   # [n,d] base features of the seen nodes (before hop aggregation)
    snaps: Optional[object] = None     # callable: list of stream steps -> list of GraphView on the same n nodes
    t: int = 0                         # current stream step
    gv: Optional[object] = None        # GraphView of G_t (Bonsai)
    elig: Optional[torch.Tensor] = None  # [n] bool, nodes that can carry a class (False = unlabelled context node)


class GECCCondenser:
    """Class-wise balanced clustering of aggregated features (GECC), made stream/loss aware:
    - membership: revealed nodes weight w_lab; unlabeled nodes enter class c with weight P_ic if
      conf>=tau (soft: every class with P_ic>=min_soft, hard: argmax only)
    - warm start from G~_{t-1}'s centroids of the same class (restart 0), fresh k-means++ for the others
    - budget per class re-allocated with the prequential per-class loss
    - more restarts when the prequential loss just jumped"""

    def __init__(self, args, dev):
        self.a, self.dev = args, dev

    def condense(self, ctx: CondenseContext) -> CondensedGraph:
        a, C = self.a, ctx.C
        P, conf = ctx.P, ctx.P.max(1).values
        Wm = torch.zeros_like(P)
        unl = ~ctx.lab_mask
        keep = unl & (conf >= ctx.tau)
        if ctx.elig is not None:
            keep &= ctx.elig
        if a.soft_membership:
            M = (P >= a.min_soft) & keep[:, None]
        else:
            M = F.one_hot(P.argmax(1), C).bool() & keep[:, None]
        Wm[M] = P[M].pow(a.conf_pow)
        Wm[ctx.lab_mask] = P[ctx.lab_mask] * a.w_lab
        mass_c, cap_c = Wm.sum(0), (Wm > 0).sum(0)
        n_c = allocate_budget(ctx.budget, mass_c, cap_c, ctx.cls_loss, a.loss_kappa, a.min_per_class)
        restarts = a.restarts + ctx.extra_restarts
        feats, labs, masses = [], [], []
        for c in range(C):
            k = int(n_c[c])
            if k == 0:
                continue
            idx = (Wm[:, c] > 0).nonzero().squeeze(1)
            X, w = ctx.agg[idx], Wm[idx, c]
            init = im = None
            if ctx.prev is not None:
                sel = ctx.prev.labels == c
                if sel.any():
                    init, im = ctx.prev.feat[sel], ctx.prev.mass[sel]
            Cx, ms = weighted_balanced_clustering(X, w, k, init, im, a.kmeans_iters, restarts, a.balance_alpha,
                                                  a.fuzziness)
            feats.append(Cx)
            masses.append(ms)
            labs.append(torch.full((k,), c, dtype=torch.long, device=self.dev))
        return CondensedGraph(torch.cat(feats), torch.cat(labs), torch.cat(masses),
                              meta=dict(n_c=n_c.tolist(), restarts=restarts))


class RandomCondenser:
    """Baseline / example of a plug-in: class-stratified random subset (revealed nodes first)."""

    def __init__(self, args, dev):
        self.a, self.dev = args, dev

    def condense(self, ctx: CondenseContext) -> CondensedGraph:
        P, C = ctx.P, ctx.C
        conf, pred = P.max(1)
        ok = ctx.lab_mask | ((conf >= ctx.tau) & (ctx.elig if ctx.elig is not None else True))
        mass_c = torch.stack([(ok & (pred == c)).sum() for c in range(C)]).float()
        n_c = allocate_budget(ctx.budget, mass_c, mass_c.long(), None, 0.0, self.a.min_per_class)
        feats, labs, masses = [], [], []
        for c in range(C):
            idx = (ok & (pred == c)).nonzero().squeeze(1)
            k = int(n_c[c])
            if k == 0:
                continue
            pr = (ctx.lab_mask[idx].float() + torch.rand(idx.numel(), device=idx.device))
            sel = idx[pr.topk(k).indices]
            feats.append(ctx.agg[sel])
            labs.append(torch.full((k,), c, dtype=torch.long, device=self.dev))
            masses.append(torch.full((k,), idx.numel() / k, device=self.dev))
        return CondensedGraph(torch.cat(feats), torch.cat(labs), torch.cat(masses))


# =============================================================================
# 6b. DyGC condenser  (Chen et al., "Evolution-consistent dynamic graph condensation", Pattern Recognition 2026)
# =============================================================================
# Mapping onto the stream: the induced graphs G_{s_1} c ... c G_{s_S=t} (S evenly spaced steps of the history) ARE a
# discrete-time dynamic graph on the node set [0:n_t) (nodes that have not arrived yet are dangling, exactly the
# paper's convention).  DyGC learns a synthetic dynamic graph (X~[S,m,d], binary spiking A~[S,m,m]) whose class-wise
# "state-evolution field" matches the real one (MMD) + a task loss from a teacher.  The final-snapshot state of the
# synthetic graph is exported in GECC's aggregated-feature space, so every downstream consumer (cond_gcn, cond_proto,
# eval) works unchanged.  Pure torch; nothing from the DyGC repo is imported (the repo needs torch_sparse/deeprobust).
class _ArctanSpike(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.save_for_backward(x)
        ctx.alpha = alpha
        return x.gt(0).float()

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        return g / (1 + ctx.alpha * x * x), None


class SpikeStructure(nn.Module):
    """Spike-induced structure evolution (repo: SNN_PGE + LIF). One LIF neuron per node pair; stimulus = standardised
    <x_i,x_j>; membrane v_t=(1-tau)v_{t-1}+tau*stim_t persists over snapshots; spike (binary edge) when v>sigmoid(vth_t),
    soft reset. Parameters do not depend on m, so the module is warm-started across stream steps."""

    def __init__(self, n_steps, alpha=1.0, vth_bias=0.0):
        super().__init__()
        self.tau = nn.Parameter(torch.zeros(()))
        self.vth = nn.Parameter(torch.randn(n_steps) + vth_bias)      # repo: randn (-> ~25-35% dense graphs); bias>0 -> sparser
        self.bn_w, self.bn_b = nn.Parameter(torch.ones(())), nn.Parameter(torch.zeros(()))
        self.alpha, self.n_steps = alpha, n_steps

    def forward(self, X):  # X [S,m,d] -> [S,m,m] symmetric binary adjacency, zero diagonal
        S, m, _ = X.shape
        tau, v, out = torch.sigmoid(self.tau), 0.0, []
        off = 1 - torch.eye(m, device=X.device)
        for j in range(S):
            s = X[j] @ X[j].T                                              # all pair stimuli without the m^2*d gather
            s = (s - s.mean()) / (s.std(unbiased=False) + 1e-5) * self.bn_w + self.bn_b
            s = s + s.T
            v = (1 - tau) * v + tau * s
            spk = _ArctanSpike.apply(v - torch.sigmoid(self.vth[self.n_steps - S + j]), self.alpha)
            v = (1 - spk) * v + spk * (tau * v)                            # v_reset = 0 (repo)
            out.append(spk * off)
        return torch.stack(out)


def _dense_norm(A):  # D^-1/2 (A+I) D^-1/2 on [..,m,m], differentiable w.r.t. A
    A = A + torch.eye(A.shape[-1], device=A.device)
    d = A.sum(-1).pow(-0.5)
    return d.unsqueeze(-1) * A * d.unsqueeze(-2)


def _evo_field(X_list, prop, K, alpha_t, rows=None):
    """State-evolution field: per snapshot j  [x, h1, .., hK], h_k = alpha_t*h_k(j-1) + (1-alpha_t)*prop(j, h_{k-1})
    (hop states smoothed over time, as in the repo's _precompute_features). Returns [n_rows, S, (K+1)*d]."""
    mem, out = [None] * K, []
    for j, X in enumerate(X_list):
        blocks, temp = [X], X
        for k in range(K):
            ag = prop(j, temp)
            if j > 0:
                ag = alpha_t * mem[k] + (1 - alpha_t) * ag
            mem[k] = ag
            blocks.append(ag)
            temp = ag
        out.append(torch.cat([b if rows is None else b[rows] for b in blocks], 1))
    return torch.stack(out, 1)


_MMD_MULT = (0.25, 0.5, 1.0, 2.0, 4.0)


def _ksum(D2, bw):  # multi-bandwidth RBF (repo: RBF, 5 kernels, factor 2)
    return sum(torch.exp(-D2 / (bw * mu)) for mu in _MMD_MULT)


class DyGCCondenser:
    """DyGC as a drop-in condenser (--condenser dygc).
    Same membership / loss-aware budget rules as GECCCondenser; real class-c state-evolution samples are matched with
    class-c synthetic nodes by (weighted) MMD; teacher = static GCN trained on revealed + confident pseudo labels.
    State kept across steps: SSE parameters, per-class synthetic features (warm start), teacher."""

    def __init__(self, args, dev):
        self.a, self.dev = args, dev
        self.gen, self.mem, self.teacher, self.first = None, {}, None, True

    def _fit_teacher(self, ctx, A_hat):
        a = self.a
        conf, pred = ctx.P.max(1)
        idx = (ctx.lab_mask | ((conf >= ctx.tau) & (ctx.elig if ctx.elig is not None else True))).nonzero().squeeze(1)
        w = torch.where(ctx.lab_mask[idx], torch.full_like(conf[idx], a.w_lab), conf[idx])
        d, ep = ctx.H.shape[1], a.dygc_teacher_epochs
        if self.teacher is None or self.teacher.d != d:
            self.teacher, ep = GCN(d, a.hidden, ctx.C, dropout=0.5).to(self.dev), a.cond_epochs
        for p in self.teacher.parameters():
            p.requires_grad_(True)
        train_gcn(self.teacher, ctx.H, A_hat, pred[idx], w, ep, a.lr, a.wd, idx=idx)
        for p in self.teacher.parameters():
            p.requires_grad_(False)
        return self.teacher

    def condense(self, ctx: CondenseContext) -> CondensedGraph:
        a, C, dev, H = self.a, ctx.C, self.dev, ctx.H
        if ctx.snaps is None or H is None:
            raise RuntimeError("dygc needs ctx.H / ctx.snaps (set in run())")
        # ---- 1. membership + loss-aware budget (identical rules to GECCCondenser) ---------------------------------
        P, conf = ctx.P, ctx.P.max(1).values
        keep = ~ctx.lab_mask & (conf >= ctx.tau)
        if ctx.elig is not None:
            keep &= ctx.elig
        M = ((P >= a.min_soft) & keep[:, None]) if a.soft_membership else (F.one_hot(P.argmax(1), C).bool() & keep[:, None])
        Wm = torch.zeros_like(P)
        Wm[M] = P[M].pow(a.conf_pow)
        Wm[ctx.lab_mask] = P[ctx.lab_mask] * a.w_lab
        n_c = allocate_budget(ctx.budget, Wm.sum(0), (Wm > 0).sum(0), ctx.cls_loss, a.loss_kappa, a.min_per_class)
        cls = [c for c in range(C) if int(n_c[c]) > 0]
        ks = [int(n_c[c]) for c in cls]
        so = np.cumsum([0] + ks)                                                  # synthetic row offsets per class
        labels_syn = torch.cat([torch.full((k,), c, dtype=torch.long, device=dev) for c, k in zip(cls, ks)])
        m = int(so[-1])
        # ---- 2. the stream history as a dynamic graph --------------------------------------------------------------
        ts = sorted(set(np.round(np.linspace(1, ctx.t, min(a.dygc_snaps, ctx.t))).astype(int).tolist()))
        gvs, S, K, at = ctx.snaps(ts), len(ts), a.depth, a.dygc_temporal_alpha
        fscale = H.float().std().clamp_min(1e-6)
        # ---- 3. real side: class-wise samples of the state-evolution field + precomputed XX, bandwidth -------------
        idxs, wxs = [], []
        for c in cls:
            idx = (Wm[:, c] > 0).nonzero().squeeze(1)
            w = Wm[idx, c]
            if idx.numel() > a.dygc_max_real:                                      # unbiased subsample of the weighted set
                idx, w = idx[torch.multinomial(w, a.dygc_max_real, replacement=False)], torch.ones(a.dygc_max_real, device=dev)
            idxs.append(idx)
            wxs.append(w / w.sum())
        ro = np.cumsum([0] + [i.numel() for i in idxs])
        with torch.no_grad():
            Fr = _evo_field([H] * S, lambda j, x: torch.sparse.mm(gvs[j].A_hat, x), K, at, torch.cat(idxs))
            Fr = Fr.reshape(Fr.shape[0], -1)
            Xr, bws, xxs = [], [], []
            for i in range(len(cls)):
                X = Fr[ro[i]:ro[i + 1]]
                sub = X[:1024]
                n_ = sub.shape[0]
                bw = (_sqd(sub, sub).sum() / max(n_ * n_ - n_, 1)).clamp_min(1e-8)
                Xr.append(X)
                bws.append(bw)
                xxs.append(wxs[i] @ _ksum(_sqd(X, X), bw) @ wxs[i])
        # ---- 4. synthetic initialisation (warm start from the previous step, new rows from real samples) ----------
        feat0 = torch.empty(S, m, H.shape[1], device=dev)
        for i, c in enumerate(cls):
            k, o, old, take = ks[i], int(so[i]), self.mem.get(c), 0
            if old is not None and a.warm_start:
                ti = torch.linspace(0, old.shape[0] - 1, S).round().long()
                take = min(k, old.shape[1])
                feat0[:, o:o + take] = old[ti][:, :take]
            if take < k:
                need = k - take
                pick = idxs[i][torch.multinomial(wxs[i], need, replacement=need > idxs[i].numel())]
                base = H[pick][None].expand(S, -1, -1)
                feat0[:, o + take:o + k] = base + 0.01 * fscale * torch.randn_like(base) if a.dygc_init == "real" else torch.randn_like(base)
        feat = nn.Parameter(feat0)
        if self.gen is None:
            self.gen = SpikeStructure(a.dygc_snaps, vth_bias=a.dygc_vth_bias).to(dev)
        opt_f = torch.optim.Adam([feat], lr=a.dygc_lr_feat * float(fscale))
        opt_g = torch.optim.Adam(self.gen.parameters(), lr=a.dygc_lr_adj)
        teacher = self._fit_teacher(ctx, gvs[-1].A_hat) if a.dygc_teacher == "gcn" else None
        coeff = torch.tensor(ks, dtype=torch.float, device=dev)
        coeff = coeff / coeff.max()
        if a.loss_kappa > 0 and ctx.cls_loss is not None and (~torch.isnan(ctx.cls_loss[cls])).any():   # loss-aware class weights
            lc = ctx.cls_loss[cls]
            lc = torch.nan_to_num(lc, nan=float(lc[~torch.isnan(lc)].mean()))
            coeff = coeff * (1 + a.loss_kappa * lc / lc.mean().clamp_min(1e-8))
        coeff = coeff / coeff.sum()
        # ---- 5. optimisation:  L = loss_factor * MMD(field) + CE(teacher(X~, A~), y~)  (repo) ----------------------
        iters = a.dygc_iters_first if self.first else a.dygc_iters
        iters = int(round(iters * (1 + ctx.extra_restarts / max(a.restart_extra, 1))))   # loss jumped -> optimise longer
        mmd = hard = torch.zeros((), device=dev)
        for _ in range(iters):
            An = _dense_norm(self.gen(feat))
            Fs = _evo_field(list(feat), lambda j, x: An[j] @ x, K, at)             # [m,S,(K+1)d]
            mmd = 0.0
            for i in range(len(cls)):
                Y = Fs[so[i]:so[i + 1]].reshape(ks[i], -1)
                xy = (wxs[i] * _ksum(_sqd(Xr[i], Y), bws[i]).mean(1)).sum()
                mmd = mmd + coeff[i] * (xxs[i] - 2 * xy + _ksum(_sqd(Y, Y), bws[i]).mean())
            loss = a.dygc_loss_factor * mmd
            if teacher is not None:
                hard = sum(F.cross_entropy(teacher(feat[j], An[j]), labels_syn) for j in range(S)) / S
                loss = loss + hard
            opt_f.zero_grad()
            opt_g.zero_grad()
            loss.backward()
            opt_f.step()
            opt_g.step()
        self.first = False
        # ---- 6. export: final-snapshot state in GECC's aggregated space (cg.adj=None as in GECC) -------------------
        with torch.no_grad():
            A = self.gen(feat)
            last = gecc_aggregate(_dense_norm(A[-1]).to_sparse(), feat[-1], a.agg_alpha, a.agg_beta, a.agg_gamma, a.depth)
            masses = []
            for i, c in enumerate(cls):
                k, Fc = ks[i], last[so[i]:so[i + 1]]
                if a.dygc_mass == "assign":                                       # real mass nearest to each synthetic node
                    ia = (Wm[:, c] > 0).nonzero().squeeze(1)
                    asg, _ = _assign(ctx.agg[ia], Fc)
                    ms = torch.zeros(k, device=dev).index_add_(0, asg, Wm[ia, c])
                    ms = ms + 0.01 * ms.sum() / k
                else:
                    ms = torch.full((k,), float(Wm[:, c].sum()) / k, device=dev)
                masses.append(ms)
                order = ms.argsort(descending=True)                               # heaviest first -> kept first on shrink
                self.mem[c] = feat[:, so[i]:so[i + 1]][:, order].detach().clone()
        return CondensedGraph(last, labels_syn, torch.cat(masses),
                              meta=dict(n_c=n_c.tolist(), dygc_S=S, dygc_iters=iters, dygc_mmd=float(mmd),
                                        dygc_hard=float(hard), dygc_density=float(A.mean()),
                                        dyn_feat=feat.detach(), dyn_adj=A.bool()))


# =============================================================================
# 6c. Bonsai condenser  (Gupta et al., "Bonsai: Gradient-free Graph Condensation for Node Classification", ICLR 2025)
# =============================================================================
# Port of main.py / utils.py / WL_Distance2.py of https://github.com/frigategnn/Bonsai (== idea-iitd/Bonsai) to the
# stream.  Gradient-free and stateless: G~_t is rebuilt from G_t at every step (cheap; no warm start needed).
# Stream adaptations (everything else follows the repo):
#   * "train" nodes of the repo -> target nodes of G_t = revealed + (optionally) confident pseudo-labelled nodes
#   * budget: the stream's node budget (reduction_rate * n_t) instead of the repo's byte budget
#   * class-distribution matching uses the stream's loss-aware per-class budget (allocate_budget, loss_kappa=0 ->
#     plain class proportions as in the repo)
#   * the decision tree only reduces the WL distance space; exported features keep every column (the GCN that is
#     evaluated on G_t needs the full feature dimension)
#   * rev-k-NN is computed chunked on the device (optionally on a sample of query nodes, repo: frac_to_sample)
def _graph_csr(gv):
    """scipy CSR (symmetric, unit weights) of a GraphView, cached on the view."""
    if "sp_csr" not in gv._c:
        import scipy.sparse as sp
        lo, hi = gv.lo.cpu().numpy(), gv.hi.cpu().numpy()
        A = sp.csr_matrix((np.ones(2 * lo.size, np.float32), (np.r_[lo, hi], np.r_[hi, lo])), shape=(gv.n, gv.n))
        A.sum_duplicates()
        A.data[:] = 1.0
        gv._c["sp_csr"] = A
    return gv._c["sp_csr"]


@torch.no_grad()
def bonsai_wl_repr(gv, X, hops=1):
    """repo WL_Distance2.compute_wl_representations: D^-1 (A+I) D^-1 X  (D = rowsum of A+I), applied `hops` times."""
    dinv = (gv.deg + 1).reciprocal()[:, None]
    R = X
    for _ in range(hops):
        R = dinv * (gv.spmm_raw(dinv * R) + dinv * R)
    return R


def bonsai_dtree_features(R, y, w, depth, max_n, seed):
    """repo utils.transform_features_with_tree: features used by the splits of a depth-50 decision tree."""
    try:
        from sklearn.tree import DecisionTreeClassifier
    except ImportError:
        return None
    n = R.shape[0]
    rs = np.random.RandomState(seed)
    sub = np.sort(rs.choice(n, max_n, replace=False)) if n > max_n else np.arange(n)
    clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
    clf.fit(R[sub], y[sub], sample_weight=w[sub])
    f = clf.tree_.feature
    used = np.unique(f[f >= 0])
    return used if used.size else None


@torch.no_grad()
def bonsai_knn_tiled(R, q, k, budget=2.5e7):
    """k nearest candidates (Euclidean, self included as in the repo's argpartition) of the query rows q.

    Tiled like knn_graph in stream_dygc_tiled.py: every temporary distance tile has at most ~`budget` elements
    (query tile x candidate tile instead of query chunk x all n candidates), and a running top-k is merged across
    candidate tiles, so the result is the same exact k-NN.  Runtime stays O(|q| n d); only peak memory drops."""
    n = R.shape[0]
    k = min(k, n)
    nq = q.numel()
    r2 = R.pow(2).sum(1)
    tile_target = max(1, int(budget))
    row_chunk = min(max(nq, 1), max(1, int(math.sqrt(tile_target))))
    col_chunk = min(n, max(1, tile_target // row_chunk))
    out = []
    for rs in range(0, nq, row_chunk):
        Q = R[q[rs:rs + row_chunk]]
        q2 = Q.pow(2).sum(1, keepdim=True)
        best_v = torch.full((Q.shape[0], k), float("inf"), dtype=R.dtype, device=R.device)
        best_i = torch.zeros((Q.shape[0], k), dtype=torch.long, device=R.device)
        for cs in range(0, n, col_chunk):
            ce = min(cs + col_chunk, n)
            D = (q2 - 2 * Q @ R[cs:ce].T + r2[None, cs:ce]).clamp_min(0)
            v, i = D.topk(min(k, ce - cs), dim=1, largest=False)
            # the global k smallest are among the previous best k and this tile's k smallest -> exact merge
            mv, mi = torch.cat((best_v, v), 1), torch.cat((best_i, i + cs), 1)
            best_v, take = mv.topk(k, dim=1, largest=False)
            best_i = mi.gather(1, take)
        out.append(best_i)
    return torch.cat(out).cpu().numpy()


@torch.no_grad()
def bonsai_knn_chunked(R, q, k, budget=2.5e7):
    """k nearest candidates (Euclidean, self included as in the repo's argpartition) of the query rows q."""
    n = R.shape[0]
    k = min(k, n)
    r2 = R.pow(2).sum(1)
    chunk = max(64, int(budget // max(n, 1)))
    out = []
    for s in range(0, q.numel(), chunk):
        Q = R[q[s:s + chunk]]
        D = (Q.pow(2).sum(1, keepdim=True) - 2 * Q @ R.T + r2[None]).clamp_min(0)
        out.append(D.topk(k, dim=1, largest=False).indices)
    return torch.cat(out).cpu().numpy()


def bonsai_knn(R, q, k, budget=2.5e7):
    return (bonsai_knn_tiled if _KNN_IMPL["impl"] == "tiled" else bonsai_knn_chunked)(R, q, k, budget)


def bonsai_rknn_celf(knn):
    """repo utils.wl2rknn + select_max_coverage_rknn_celf: reverse-k-NN sets, then lazy-greedy (CELF) max coverage.
    Returns candidate positions in selection order (only candidates that are in somebody's k-NN, as in the repo)."""
    import heapq
    nq, k = knn.shape
    flat = knn.reshape(-1)
    qid = np.repeat(np.arange(nq), k)
    o = np.argsort(flat, kind="stable")
    keys, starts = np.unique(flat[o], return_index=True)
    lists = np.split(qid[o], starts[1:])
    covered = np.zeros(nq, bool)
    fresh = np.zeros(len(keys), np.int64)            # iteration at which the cached gain was computed
    heap = [(-len(l), i) for i, l in enumerate(lists)]
    heapq.heapify(heap)
    order, it = [], 0
    while heap:
        g, i = heapq.heappop(heap)
        if g == 0:                                   # nothing left to cover: append the rest (repo behaviour)
            order.append(i)
            order.extend(j for _, j in sorted(heap))
            break
        if fresh[i] == it:
            order.append(i)
            covered[lists[i]] = True
            it += 1
        else:
            fresh[i] = it
            heapq.heappush(heap, (-int((~covered[lists[i]]).sum()), i))
    return keys[np.asarray(order, dtype=np.int64)]


def bonsai_budget_select(ranked, A, budget, patience):
    """repo rknn_sorted2budget_select_merged (node budget): add 1-hop ego graphs of the ranked exemplars while the
    merged node count stays within budget; stop after `patience` consecutive rejections."""
    sel = np.zeros(A.shape[0], bool)
    count, centers, miss = 0, [], 0
    for c in ranked:
        ego = np.r_[c, A.indices[A.indptr[c]:A.indptr[c + 1]]]
        new = ego[~sel[ego]]
        if count + new.size <= budget:
            sel[new] = True
            count += new.size
            centers.append(c)
            miss = 0
        else:
            miss += 1
            if miss > patience:
                break
    return np.asarray(centers, dtype=np.int64), sel, count


def bonsai_ego_edges(A, V, centers, chunk=200000):
    """Edges of the merged graph in the repo: union over exemplars c of the edges induced by the closed
    neighbourhood N[c]  ->  edge (u,v) of G[V] is kept iff u or v is an exemplar or they share an exemplar neighbour."""
    AV = A[V][:, V].tocoo()
    keep = AV.row < AV.col
    u, v = AV.row[keep], AV.col[keep]
    cm = np.zeros(len(V), bool)
    cm[np.searchsorted(V, centers)] = True
    ok = cm[u] | cm[v]
    rest = np.nonzero(~ok)[0]
    if rest.size and centers.size:
        Mc = A[V][:, centers].tocsr()
        for s in range(0, rest.size, chunk):
            r = rest[s:s + chunk]
            ok[r] = np.asarray(Mc[u[r]].multiply(Mc[v[r]]).sum(1)).ravel() > 0
    return V[u[ok]], V[v[ok]]


def bonsai_ppr(Asub, pers, alpha=0.85, iters=100, tol=1e-6):
    """Personalised PageRank (networkx.pagerank semantics: dangling mass goes to the personalisation vector)."""
    n = Asub.shape[0]
    deg = np.asarray(Asub.sum(1)).ravel()
    dang = deg == 0
    dinv = np.where(dang, 0.0, 1.0 / np.maximum(deg, 1e-12))
    x = pers.copy()
    for _ in range(iters):
        xn = alpha * (Asub @ (x * dinv)) + (alpha * x[dang].sum() + 1 - alpha) * pers
        err = np.abs(xn - x).sum()
        x = xn
        if err < n * tol:
            break
    return x


class BonsaiCondenser:
    """Bonsai as a drop-in condenser (--condenser bonsai). Output: real subgraph of G_t (feat = base features H,
    adj = its normalised adjacency, target rows = revealed / pseudo-labelled nodes, other rows = context) or, with
    --bonsai_export agg, the target nodes in GECC's aggregated space with identity adjacency."""

    def __init__(self, args, dev):
        self.a, self.dev = args, dev

    def condense(self, ctx: CondenseContext) -> CondensedGraph:
        import scipy.sparse as sp
        a, C, dev = self.a, ctx.C, self.dev
        if ctx.H is None or ctx.gv is None:
            raise RuntimeError("bonsai needs ctx.H / ctx.gv (set in run())")
        gv, H, n = ctx.gv, ctx.H, ctx.H.shape[0]
        rng = np.random.RandomState(a.seed + 7919 * ctx.t)
        # ---- a. target ("train") nodes, hard labels, weights -------------------------------------------------------
        conf, pred = ctx.P.max(1)
        cand_m = ctx.lab_mask.clone()
        if a.bonsai_pseudo:
            cand_m |= (conf >= ctx.tau) & (ctx.elig if ctx.elig is not None else True)
        w_all = torch.where(ctx.lab_mask, torch.full_like(conf, a.w_lab), conf.pow(a.conf_pow)) * cand_m
        cand = cand_m.nonzero().squeeze(1)
        nc = cand.numel()
        # ---- b. WL (computation-tree) representation of the targets --------------------------------------------------
        R = bonsai_wl_repr(gv, H if a.bonsai_feat == "base" else ctx.agg, a.bonsai_wl_hops)[cand].float()
        # ---- c. decision-tree feature selection (distance space only) ------------------------------------------------
        n_used = R.shape[1]
        if a.bonsai_dtree and nc > 1 and pred[cand].unique().numel() > 1:
            used = bonsai_dtree_features(R.cpu().numpy(), pred[cand].cpu().numpy(), w_all[cand].cpu().numpy(),
                                         a.bonsai_dtree_depth, a.bonsai_dtree_max, a.seed + ctx.t)
            if used is not None:
                R = R[:, torch.from_numpy(used).to(dev)]
                n_used = int(used.size)
        # ---- d. reverse-k-NN + CELF max coverage -> ranking of exemplars ---------------------------------------------
        m_q = min(max(int(a.bonsai_sample_frac * nc), 1), nc, a.bonsai_max_query)
        q = np.arange(nc) if m_q == nc else np.sort(rng.choice(nc, m_q, replace=False))
        knn = bonsai_knn(R, torch.from_numpy(q).to(dev), a.bonsai_k)
        cand_np = cand.cpu().numpy()
        ranked = cand_np[bonsai_rknn_celf(knn)]                                    # global node ids, best first
        # ---- e. budget fill with ego graphs: 1x (-> og size) and upscaled ---------------------------------------------
        A = _graph_csr(gv)
        budget = int(ctx.budget)
        _, _, ogsize = bonsai_budget_select(ranked, A, budget, a.bonsai_patience)
        up = 1.0 / max(1.0 - a.bonsai_upscale_m, 1e-6)                             # repo: 1 + m/(1-m)
        centers, maskU, _ = bonsai_budget_select(ranked, A, int(budget * up), a.bonsai_patience)
        if centers.size == 0:                                                      # every ego exceeds the budget
            centers = ranked[:budget]
            maskU = np.zeros(n, bool)
            maskU[centers] = True
        if ogsize == 0:
            ogsize = min(budget, int(maskU.sum()))
        V = np.nonzero(maskU)[0]
        if a.bonsai_edges == "ego":
            eu, ev = bonsai_ego_edges(A, V, centers)
        else:
            AV = A[V][:, V].tocoo()
            k_ = AV.row < AV.col
            eu, ev = V[AV.row[k_]], V[AV.col[k_]]
        # ---- f. personalised PageRank pruning back to og size --------------------------------------------------------
        in_g = maskU.copy()
        todel = len(V) - ogsize
        if todel > 0:
            lu, lv = np.searchsorted(V, eu), np.searchsorted(V, ev)
            Asub = sp.csr_matrix((np.ones(2 * lu.size), (np.r_[lu, lv], np.r_[lv, lu])), shape=(len(V), len(V)))
            pers = np.zeros(len(V))
            pers[np.searchsorted(V, centers)] = 1.0 / centers.size
            pr = bonsai_ppr(Asub, pers, a.bonsai_ppr_alpha)
            in_g[V[np.argsort(pr, kind="stable")[:todel]]] = False
        # ---- g. class-distribution matching (loss-aware per-class targets) -------------------------------------------
        cand_g, pred_g, conf_g = cand_m.cpu().numpy(), pred.cpu().numpy(), conf.cpu().numpy()
        rank = np.full(n, np.inf)
        rank[ranked] = np.arange(ranked.size)
        n_tgt = int((in_g & cand_g).sum())
        mass_c = torch.zeros(C, device=dev).index_add_(0, pred[cand], w_all[cand])
        cap_c = torch.bincount(pred[cand], minlength=C)
        want = allocate_budget(n_tgt, mass_c, cap_c, ctx.cls_loss, a.loss_kappa, a.min_per_class).cpu().numpy()
        added = []
        for c in range(C):
            cur_nodes = np.nonzero(in_g & cand_g & (pred_g == c))[0]
            cur, lo_b, hi_b = cur_nodes.size, (1 - a.bonsai_match_tol) * want[c], (1 + a.bonsai_match_tol) * want[c]
            if cur < lo_b:                                                         # add best-ranked missing nodes
                pool = np.nonzero(cand_g & (pred_g == c) & ~in_g)[0]
                pool = pool[np.lexsort((-conf_g[pool], rank[pool]))]
                take = pool[:int(math.ceil(lo_b - cur))]
                in_g[take] = True
                added.append(take)
            elif cur > hi_b:                                                       # drop worst-ranked targets
                srt = cur_nodes[np.argsort(rank[cur_nodes], kind="stable")]
                in_g[srt[-(cur - int(hi_b)):]] = False
        # ---- final edge set: surviving merged edges + induced edges of the added nodes --------------------------------
        ke = in_g[eu] & in_g[ev]
        eu, ev = eu[ke], ev[ke]
        if added:
            add = np.concatenate(added)
            Sa = A[add].tocoo()
            ok = in_g[Sa.col]
            eu, ev = np.r_[eu, add[Sa.row[ok]]], np.r_[ev, Sa.col[ok]]
        V = np.nonzero(in_g)[0]
        lo, hi = np.minimum(eu, ev), np.maximum(eu, ev)
        key = np.unique(lo.astype(np.int64) * n + hi)
        lo_l, hi_l = np.searchsorted(V, key // n), np.searchsorted(V, key % n)
        # ---- export ---------------------------------------------------------------------------------------------------
        Vt = torch.from_numpy(V).to(dev)
        tgt_l = torch.from_numpy(np.nonzero(cand_g[V])[0]).to(dev)
        Vtt = Vt[tgt_l]
        meta = dict(bonsai_nodes=int(V.size), bonsai_edges=int(key.size), bonsai_targets=int(tgt_l.numel()),
                    bonsai_exemplars=int(centers.size), bonsai_cand=int(nc), bonsai_wl_dims=n_used,
                    bonsai_queries=int(m_q), n_c=want.tolist(), node_ids=V)
        if a.bonsai_export == "agg":
            return CondensedGraph(ctx.agg[Vtt], pred[Vtt], w_all[Vtt], meta=meta)
        sub = GraphView(torch.from_numpy(lo_l).to(dev), torch.from_numpy(hi_l).to(dev), int(V.size))
        return CondensedGraph(H[Vt], pred[Vt], w_all[Vt], adj=sub.A_hat, meta=meta, target=tgt_l,
                              proto=(ctx.agg[Vtt], pred[Vtt], w_all[Vtt]))


CONDENSERS = {"bonsai": BonsaiCondenser, "gecc": GECCCondenser, "random": RandomCondenser,
              "dygc": DyGCCondenser}   # register new condensers here


# =============================================================================
# 7. COMBINING EXPERTS (prequential buffer, hedge / stack / fixed, temperature, threshold)
# =============================================================================
def mix_probs(Pe, w, logT):
    Pm = (Pe * w[None, :, None]).sum(1).clamp_min(1e-8)
    return F.softmax(Pm.log() / math.exp(logT), 1)


class ExpertBuffer:
    """Honest out-of-sample predictions: expert probabilities made BEFORE the node's label was used."""

    def __init__(self):
        self.P, self.y, self.t = [], [], []

    def add(self, Pe, y, t):
        self.P.append(Pe.detach())
        self.y.append(y)
        self.t.append(torch.full_like(y, t))

    def get(self, t_now, decay):
        if not self.P:
            return None
        P, y, tt = torch.cat(self.P), torch.cat(self.y), torch.cat(self.t)
        return P, y, decay ** (t_now - tt).float()


class Combiner:
    def __init__(self, names, args, dev):
        self.names, self.a, self.dev = names, args, dev
        M = len(names)
        self.w = torch.full((M,), 1.0 / M, device=dev)
        if args.combiner == "fixed" and args.fixed_w:
            fw = torch.tensor([float(v) for v in args.fixed_w.split(",")], device=dev)
            self.w = fw / fw.sum()
        self.logT = 0.0

    def _w(self, avail):
        w = self.w[[self.names.index(n) for n in avail]]
        return w / w.sum()

    def mix(self, Pd: Dict[str, torch.Tensor]):
        names = [n for n in self.names if n in Pd]
        return mix_probs(torch.stack([Pd[n] for n in names], 1), self._w(names), self.logT)

    def mix_stack(self, Pe):
        return mix_probs(Pe, self.w / self.w.sum(), self.logT)

    def refit(self, buf: ExpertBuffer, t):
        got = buf.get(t, self.a.buffer_decay)
        if got is None:
            return
        Pe, y, om = got
        B, M = Pe.shape[0], Pe.shape[1]
        ar = torch.arange(B, device=Pe.device)
        if self.a.combiner == "hedge":
            nll = -Pe[ar, :, y].clamp_min(1e-8).log()                          # [B,M]
            mean = (om[:, None] * nll).sum(0) / om.sum()
            w = F.softmax(-self.a.hedge_beta * mean, 0)
            self.w = (1 - self.a.share) * w + self.a.share / M                 # fixed-share (non-stationarity)
        elif self.a.combiner == "stack":
            th = self.w.log().clone().requires_grad_(True)
            opt = torch.optim.Adam([th], lr=0.1)
            for _ in range(100):
                opt.zero_grad()
                w = F.softmax(th, 0)
                pm = (Pe * w[None, :, None]).sum(1).clamp_min(1e-8)[ar, y]
                loss = -(om * pm.log()).sum() / om.sum() + self.a.stack_l2 * (w - 1.0 / M).pow(2).sum()
                loss.backward()
                opt.step()
            self.w = F.softmax(th.detach(), 0)
        w = self.w / self.w.sum()
        lp = (Pe * w[None, :, None]).sum(1).clamp_min(1e-8).log()
        best = (1e9, 0.0)
        for lt in np.linspace(-1, 1, 21):                                      # temperature calibration
            nll = -(om * F.log_softmax(lp / math.exp(lt), 1)[ar, y]).sum().item() / om.sum().item()
            if nll < best[0]:
                best = (nll, float(lt))
        self.logT = best[1]

    def threshold(self, buf: ExpertBuffer, t):
        a = self.a
        got = buf.get(t, a.buffer_decay)
        if got is None or got[0].shape[0] < 50:
            return a.thr_init
        Pe, y, om = got
        Pm = self.mix_stack(Pe)
        conf, pred = Pm.max(1)
        o = conf.argsort(descending=True)
        ok = (pred[o] == y[o]).float() * om[o]
        prec = ok.cumsum(0) / om[o].cumsum(0)
        good = (prec >= a.thr_target).nonzero()
        thr = a.thr_max if good.numel() == 0 else conf[o][good.max()].item()
        return float(min(max(thr, a.thr_min), a.thr_max))


# =============================================================================
# 8. PIPELINE
# =============================================================================
PRESETS = {  # alpha, beta, gamma, fuzziness, depth, reduction rate   (GECC repo values where they exist)
    "cora": (0.9, 0.9, -0.1, 1.3, 2, 0.1), "citeseer": (0.5, 0.9, -0.3, 1.3, 2, 0.1),
    "pubmed": (0.3, 0.9, -0.2, 1.1, 2, 0.1), "flickr": (0.2, 0.0, 0.3, 1.0, 2, 0.01),
    "reddit": (0.2, 0.9, 0.7, 1.0, 2, 0.001), "ogbn-arxiv": (0.5, 0.0, 0.6, 1.0, 2, 0.01),
    "ogbn-arxiv-real": (0.5, 0.0, 0.6, 1.0, 2, 0.01),
    "ogbn-products": (0.1, 0.0, 0.9, 1.0, 2, 0.001),
}
DEFAULT_PRESET = (0.3, 0.9, 0.0, 1.0, 2, 0.1)   # wikics / photo / bitcoin ... : untuned


def get_args(argv=None):
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    B = argparse.BooleanOptionalAction
    g = p.add_argument
    g("--dataset", default="cora")
    g("--data_root", default="./data")
    g("--custom_path", default=None)
    g("--T", type=int, default=100)
    g("--k_labels", type=int, default=1, help="labels revealed per class per step")
    g("--arrival", default="strat_random", choices=["strat_random", "strat_temporal", "temporal", "snapshot"],
      help="strat_random: class-stratified random order | strat_temporal: per class by node time | temporal: by "
           "node time (real order, class mix drifts) | snapshot: set by --snapshot_time")
    # ---- the experiment settings ----
    g("--label_mode", default="scarce", choices=["scarce", "all"],
      help="scarce: k labels / class / step | all: every train-split node that has arrived is labelled")
    g("--pseudo", default="ensemble", choices=["ensemble", "off", "oracle"],
      help="ensemble: pseudo-labels from the expert ensemble enter condensation | off: only revealed labels | "
           "oracle: the nodes the ensemble selects, but with their TRUE labels (upper bound for pseudo-labelling)")
    g("--run_name", default=None, help="names the output: <out_dir>/stream_<run_name>.json (default: from the setting)")
    g("--knn_impl", default="tiled", choices=["tiled", "chunked"], help="exact kNN searches: tiled (bounded memory) | chunked")
    # ---- dynamic datasets ----
    g("--unlabeled", default="context", choices=["context", "drop", "class"],
      help="nodes without a dataset label (Tmall buyers, Elliptic unknown, DGraph-Fin background)")
    g("--snapshot_time", action="store_true", help="one natural snapshot (distinct node time) = one stream step")
    g("--n_snapshots", type=int, default=0, help=">0: group the distinct node times into this many snapshots")
    g("--merge_time", type=int, default=1, help="merge every k consecutive distinct node times")
    g("--feat_time", default="arrival", choices=["arrival", "last"], help="time-varying features: arrival snapshot | last")
    g("--allow_feat_fallback", action="store_true",
      help="no raw features + feat_mode raw/both: fall back to fuse (default: stop with exit code 3)")
    g("--synth_n", type=int, default=6000)
    g("--synth_C", type=int, default=5)
    g("--synth_d", type=int, default=32)
    g("--synth_drift", type=float, default=1.0)
    g("--val_frac", type=float, default=0.1)
    g("--test_frac", type=float, default=0.3)
    g("--topup", action=B, default=True, help="if a class has <k new train nodes, top up from older unlabeled ones")
    # features
    g("--feat_mode", default="raw", choices=["raw", "fuse", "both"])
    g("--fuse_dim", type=int, default=150)
    g("--fuse_eta", type=float, default=0.05)
    g("--fuse_lam_sup", type=float, default=1.0)
    g("--fuse_lam_semi", type=float, default=2.0)
    g("--fuse_mod_w", type=float, default=1.0)
    g("--fuse_iters_first", type=int, default=60)
    g("--fuse_iters", type=int, default=20)
    g("--fuse_iters_labels", type=int, default=10)
    g("--fuse_walks", type=int, default=10)
    g("--fuse_walk_len", type=int, default=5)
    g("--fuse_attn_tau", type=float, default=0.5)
    g("--fuse_weight", type=float, default=1.0)
    # experts
    g("--experts", default="lp,ls,cond_gcn,cond_proto")
    g("--lp_alpha", type=float, default=0.9)
    g("--lp_iters", type=int, default=30)
    g("--lp_eps", type=float, default=0.05)
    g("--ls_feat", default="agg", choices=["agg", "base"])
    g("--ls_knn", type=int, default=10)
    g("--ls_lambda", type=float, default=2.0)
    g("--ls_tau", type=float, default=0.1)
    g("--ls_iters", type=int, default=20)
    g("--proto_tau", type=float, default=0.5)
    # combiner / pseudo labels
    g("--combiner", default="hedge", choices=["hedge", "stack", "fixed"])
    g("--fixed_w", default=None)
    g("--hedge_beta", type=float, default=5.0)
    g("--share", type=float, default=0.05)
    g("--stack_l2", type=float, default=0.1)
    g("--buffer_decay", type=float, default=0.97)
    g("--thr_target", type=float, default=0.8)
    g("--thr_min", type=float, default=0.5)
    g("--thr_max", type=float, default=0.95)
    g("--thr_init", type=float, default=0.7)
    # condensation
    g("--condenser", default="gecc", choices=list(CONDENSERS))
    g("--reduction_rate", type=float, default=-1, help="relative to #seen nodes; -1 = preset")
    g("--n_syn", type=int, default=0, help=">0: fixed synthetic budget instead of a rate")
    g("--min_per_class", type=int, default=1)
    g("--agg_alpha", type=float, default=None)
    g("--agg_beta", type=float, default=None)
    g("--agg_gamma", type=float, default=None)
    g("--depth", type=int, default=None)
    g("--fuzziness", type=float, default=None)
    g("--restarts", type=int, default=3)
    g("--kmeans_iters", type=int, default=20)
    g("--balance_alpha", type=float, default=0.1)
    g("--soft_membership", action=B, default=True)
    g("--min_soft", type=float, default=0.25)
    g("--w_lab", type=float, default=3.0)
    g("--conf_pow", type=float, default=1.0)
    g("--loss_kappa", type=float, default=0.0, help="loss-driven class-budget re-allocation (0 = plain GECC budget; "
      "earlier runs used 0.5). Uses the experts' prequential loss, so it is OFF by default to keep the condenser "
      "identical in all settings")
    g("--restart_extra", type=int, default=0, help="extra k-means restarts when the prequential loss jumps (earlier runs: 4)")
    g("--loss_ema", type=float, default=0.7)
    g("--warm_start", action=B, default=True)
    # DyGC (--condenser dygc); depth / agg_* / loss_kappa / w_lab / min_soft are shared with GECC
    g("--dygc_snaps", type=int, default=4, help="#evenly spaced stream steps used as snapshots of the dynamic graph")
    g("--dygc_temporal_alpha", type=float, default=0.1, help="temporal smoothing of hop states (repo: temporal_alpha)")
    g("--dygc_iters_first", type=int, default=100)
    g("--dygc_iters", type=int, default=30, help="warm-started iterations per stream step")
    g("--dygc_lr_feat", type=float, default=0.01, help="x feature scale (std of the base features)")
    g("--dygc_lr_adj", type=float, default=0.01)
    g("--dygc_loss_factor", type=float, default=10.0, help="MMD weight (repo: loss_factor)")
    g("--dygc_teacher", default="gcn", choices=["gcn", "none"], help="gcn: static GCN on revealed+pseudo labels; none: MMD only")
    g("--dygc_teacher_epochs", type=int, default=50)
    g("--dygc_vth_bias", type=float, default=0.0, help="shift of the initial spike thresholds (0 = repo); >0 gives sparser synthetic graphs")
    g("--dygc_max_real", type=int, default=2048, help="max real samples per class in the MMD")
    g("--dygc_init", default="real", choices=["real", "randn"], help="new synthetic rows: real samples (+noise) | N(0,1) as in the repo")
    g("--dygc_mass", default="assign", choices=["assign", "uniform"], help="cg.mass: nearest-real-mass | uniform per class")
    # Bonsai (--condenser bonsai); min_per_class / loss_kappa / w_lab / conf_pow are shared with GECC
    g("--bonsai_k", type=int, default=5, help="k of the reverse-k-NN (repo default)")
    g("--bonsai_feat", default="base", choices=["base", "agg"], help="input of the WL representation: base features H (repo: x) | GECC-aggregated")
    g("--bonsai_wl_hops", type=int, default=1, help="hops of D^-1(A+I)D^-1 for the WL representation (repo: 1)")
    g("--bonsai_dtree", action=B, default=True, help="decision-tree feature selection of the WL space (repo)")
    g("--bonsai_dtree_depth", type=int, default=50)
    g("--bonsai_dtree_max", type=int, default=20000, help="max #target nodes used to fit the tree")
    g("--bonsai_sample_frac", type=float, default=1.0, help="fraction of targets used as rev-k-NN queries (repo: frac_to_sample)")
    g("--bonsai_max_query", type=int, default=20000, help="hard cap on rev-k-NN query nodes (time / memory)")
    g("--bonsai_pseudo", action=B, default=True, help="targets = revealed + confident pseudo-labelled nodes (--no-bonsai_pseudo: revealed only)")
    g("--bonsai_upscale_m", type=float, default=0.9, help="fill budget/(1-m) with egos, then PPR-prune to the 1x size (repo: m=0.9)")
    g("--bonsai_ppr_alpha", type=float, default=0.85)
    g("--bonsai_edges", default="ego", choices=["ego", "induced"], help="ego: union of exemplar ego-graph edges (repo) | induced subgraph")
    g("--bonsai_match_tol", type=float, default=0.01, help="class-distribution matching tolerance (repo: 1%%)")
    g("--bonsai_patience", type=int, default=100, help="stop the budget fill after this many consecutive rejections")
    g("--bonsai_export", default="subgraph", choices=["subgraph", "agg"],
      help="subgraph: real nodes + normalised adjacency (Bonsai) | agg: target nodes in GECC's aggregated space, identity adj")
    # GCNs / evaluation
    g("--hidden", type=int, default=128)
    g("--lr", type=float, default=0.01)
    g("--wd", type=float, default=5e-4)
    g("--mass_weighted", action=B, default=True, help="cond-expert loss weighted by cluster mass")
    g("--cond_epochs", type=int, default=200)
    g("--cond_epochs_warm", type=int, default=100)
    g("--eval_epochs", type=int, default=300)
    g("--eval_runs", type=int, default=3)
    g("--eval_every", type=int, default=10)
    g("--baselines", action=B, default=True, help="also train GCNs on the full induced graph G_t (same labels / + pseudo labels)")
    g("--pos_class", type=int, default=-1,
      help="binary datasets: class whose F1 is reported as f1_pos (-1 = minority class, e.g. illicit on Elliptic)")
    g("--select_metric", default="acc", choices=["acc", "f1_macro"],
      help="validation metric used to pick the best epoch of the evaluation GCNs (f1_macro suits imbalanced data)")
    g("--seed", type=int, default=1)
    g("--gpu", type=int, default=0)
    g("--out_dir", default=None, help="default ./results/<run_name>")
    g("--save_cond", action="store_true")
    a = p.parse_args(argv)
    pr = PRESETS.get(a.dataset.lower(), DEFAULT_PRESET)
    for name, v in zip(["agg_alpha", "agg_beta", "agg_gamma", "fuzziness", "depth"], pr[:5]):
        if getattr(a, name) is None:
            setattr(a, name, v)
    if a.reduction_rate < 0:
        a.reduction_rate = pr[5]
    if a.label_mode == "all" and a.pseudo != "off":
        p.error("--label_mode all labels every train node: use --pseudo off")
    tag = "all" if a.label_mode == "all" else {"off": "scarce", "ensemble": "pseudo", "oracle": "oracle"}[a.pseudo]
    a.setting = f"{a.feat_mode}_{tag}"
    if a.run_name is None:
        a.run_name = f"{a.dataset}_{a.condenser}{'' if a.knn_impl == 'tiled' else '-chunked'}_{a.feat_mode}_{tag}_s{a.seed}"
    if a.out_dir is None:
        a.out_dir = os.path.join("results", a.run_name)
    a.code_version = CODE_VERSION
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    if a.gpu >= 0 and a.device == "cpu":
        print("CUDA not available -> CPU")
    return a


def reveal(st, labeled_np, n_prev, n_t, k, topup, rng):
    """k labels per class from TRAIN-POOL nodes; new arrivals first, older unlabeled ones as top-up."""
    yy = st.y[:n_t]
    cand = np.arange(n_prev, n_t)[st.pool[n_prev:n_t]]
    old_free = st.pool[:n_prev] & ~labeled_np[:n_prev]
    out = []
    for c in range(st.C):
        cn = cand[yy[cand] == c]
        if len(cn) >= k:
            pick = rng.choice(cn, k, replace=False)
        else:
            pick = cn
            if topup and n_prev > 0:
                old = np.nonzero(old_free & (yy[:n_prev] == c))[0]
                if len(old):
                    pick = np.concatenate([cn, rng.choice(old, min(k - len(cn), len(old)), replace=False)])
        out.append(pick)
    return np.concatenate(out).astype(np.int64)


def reveal_all(st, n_prev, n_t):
    """--label_mode all: every train-split node that arrived at this step is labelled."""
    return (np.arange(n_prev, n_t)[st.pool[n_prev:n_t]]).astype(np.int64)


@torch.no_grad()
def pseudo_diagnostics(Pe, conf, pred, sel, unl, yy, C, tau, n_bins=15):
    """Quality of the pseudo-labels on the unlabelled (labellable) nodes, measured against the hidden truth.
    Logged only - never fed back. pl_acc_<e>/pl_cov_<e>/pl_prec_<e>: each expert alone (argmax / share with
    max-prob >= tau / accuracy on that share); pl_agree_*: all experts agree; pl_ece: calibration of the
    ensemble; per class: pl_n_sel_c (selected, by predicted class), pl_prec_c (precision per predicted class),
    pl_rec_c (share of the unlabelled nodes of TRUE class c that received a correct pseudo-label)."""
    d = {}
    if not unl.any():
        return d
    yu = yy[unl]
    for n, Pn in Pe.items():
        cu, pu = Pn[unl].max(1)
        s_ = cu >= tau
        d[f"pl_acc_{n}"] = (pu == yu).float().mean().item()
        d[f"pl_cov_{n}"] = s_.float().mean().item()
        d[f"pl_prec_{n}"] = (pu[s_] == yu[s_]).float().mean().item() if s_.any() else None
    if len(Pe) > 1:
        preds = torch.stack([Pn[unl].argmax(1) for Pn in Pe.values()], 1)
        agree = (preds == preds[:, :1]).all(1)
        d["pl_agree_frac"] = agree.float().mean().item()
        d["pl_agree_acc"] = (preds[agree, 0] == yu[agree]).float().mean().item() if agree.any() else None
    cu, ok = conf[unl], (pred[unl] == yu).float()
    b = (cu * n_bins).long().clamp(max=n_bins - 1)
    d["pl_ece"] = float(sum((b == i).float().mean() * (ok[b == i].mean() - cu[b == i].mean()).abs()
                            for i in range(n_bins) if (b == i).any()))
    ys, ps = yy[sel], pred[sel]
    nsel = torch.bincount(ps, minlength=C)
    corr = torch.bincount(ps[ps == ys], minlength=C)
    ntrue = torch.bincount(yu, minlength=C)
    d["pl_n_sel_c"] = nsel.tolist()
    d["pl_prec_c"] = [round(float(corr[c] / nsel[c]), 4) if nsel[c] > 0 else None for c in range(C)]
    d["pl_rec_c"] = [round(float(corr[c] / ntrue[c]), 4) if ntrue[c] > 0 else None for c in range(C)]
    return d


def compute_experts(names, H, agg, gv, lab_idx, lab_y, cond_prev, cond_model, knn, version, C, a):
    out = {}
    if "lp" in names:
        out["lp"] = label_propagation(gv.A_hat, lab_idx, lab_y, C, a.lp_alpha, a.lp_iters, a.lp_eps)
    if "ls" in names:
        Z = agg if a.ls_feat == "agg" else H
        ki, kw = knn.get(Z, version, a.ls_knn)
        out["ls"] = laplacian_shot(Z, lab_idx, lab_y, C, ki, kw, a.ls_lambda, a.ls_tau, a.ls_iters)
    if cond_prev is not None:
        if "cond_gcn" in names:
            out["cond_gcn"] = cond_model.predict(H, gv.A_hat)
        if "cond_proto" in names:
            out["cond_proto"] = proto_expert(agg, cond_prev, C, a.proto_tau)
    return out


@torch.no_grad()
def cls_metrics(pred, y, C, pos=None):
    """accuracy, macro-F1 (over the classes present in y) and, for binary tasks, precision / recall / F1 of the
    positive class `pos`.  F1_c = 2 TP_c / (#predicted c + #true c)  (= 0 when the class is never predicted)."""
    out = dict(acc=(pred == y).float().mean().item())
    tp = torch.bincount(y[pred == y], minlength=C).float()
    n_pred = torch.bincount(pred, minlength=C).float()
    n_true = torch.bincount(y, minlength=C).float()
    f1 = 2 * tp / (n_pred + n_true).clamp_min(1e-12)
    present = n_true > 0
    out["f1_macro"] = f1[present].mean().item() if present.any() else float("nan")
    if pos is not None:
        out["f1_pos"] = f1[pos].item()
        out["prec_pos"] = (tp[pos] / n_pred[pos]).item() if n_pred[pos] > 0 else 0.0
        out["rec_pos"] = (tp[pos] / n_true[pos]).item() if n_true[pos] > 0 else float("nan")
    return out


@torch.no_grad()
def metrics_of(model, H, A_hat, y, idx, C, pos=None):
    return cls_metrics(model(H, A_hat)[idx].argmax(1), y[idx], C, pos)


@torch.no_grad()
def acc_of(model, H, A_hat, y, idx):
    return (model(H, A_hat)[idx].argmax(1) == y[idx]).float().mean().item()


def _selector(H, A_hat, y, val_idx, a, C):
    if not val_idx.numel():
        return None
    if a.select_metric == "f1_macro":
        return lambda mm: metrics_of(mm, H, A_hat, y, val_idx, C)["f1_macro"]
    return lambda mm: acc_of(mm, H, A_hat, y, val_idx)


def eval_condensed(cg, H, A_hat, y, val_idx, test_idx, a, C, pos=None):
    """returns {metric: (mean, std)} over a.eval_runs GCNs trained on G~ only."""
    runs = []
    for r in range(a.eval_runs):
        seed_all(a.seed + 100 + r)
        m = GCN(H.shape[1], a.hidden, C).to(H.device)
        y_syn = cg.labels if cg.target is None else cg.labels[cg.target]
        train_gcn(m, cg.feat, cg.adj, y_syn, None, a.eval_epochs, a.lr, a.wd, idx=cg.target,
                  select=_selector(H, A_hat, y, val_idx, a, C))
        runs.append(metrics_of(m, H, A_hat, y, test_idx, C, pos))
    return {k: (float(np.nanmean([r[k] for r in runs])), float(np.nanstd([r[k] for r in runs]))) for k in runs[0]}


def eval_full(H, A_hat, y, idx, ylab, w, val_idx, test_idx, a, C, pos=None):
    seed_all(a.seed + 200)
    m = GCN(H.shape[1], a.hidden, C, dropout=0.5).to(H.device)
    train_gcn(m, H, A_hat, ylab, w, a.eval_epochs, a.lr, a.wd, idx=idx, select=_selector(H, A_hat, y, val_idx, a, C))
    return metrics_of(m, H, A_hat, y, test_idx, C, pos)


def _save(path, a, logs, summary=None):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(dict(args={k: v for k, v in vars(a).items()}, summary=summary, logs=logs), f, indent=1, default=str)
    os.replace(tmp, path)                                            # never leaves a half-written JSON behind


def run(a):
    _KNN_IMPL["impl"] = a.knn_impl
    seed_all(a.seed)
    dev = torch.device(a.device)
    os.makedirs(a.out_dir, exist_ok=True)
    json_path = os.path.join(a.out_dir, f"stream_{a.run_name}.json")
    print(f"[run] {a.run_name}  setting={a.setting}  condenser={a.condenser}  knn={a.knn_impl}  -> {json_path}")
    T_start = time.time()
    raw = load_graph(a)
    if raw.x is None and a.feat_mode != "fuse":
        if not a.allow_feat_fallback:
            print(f"NO_FEATURES: {a.dataset} has no raw node features, feat_mode '{a.feat_mode}' is impossible (exit 3)")
            sys.exit(3)
        print("graph has no node features -> feat_mode='fuse'")
        a.feat_mode = "fuse"
    st = build_stream(raw, a)
    C, T = st.C, st.T
    print(f"{a.dataset}: N={st.N} edges={len(st.e_lo)} classes={C} T={T} k={a.k_labels} label_mode={a.label_mode} "
          f"pseudo={a.pseudo} pool={int(st.pool.sum())} val={int(st.val.sum())} test={int(st.test.sum())} dev={dev}")
    if a.label_mode == "scarce" and a.k_labels * C * T > st.pool.sum():
        print("WARNING: k*C*T exceeds the train pool - late steps will reveal fewer labels")
    pos = None                                                       # positive class for f1_pos (binary only)
    if C == 2:
        pos = a.pos_class if a.pos_class >= 0 else int(np.argmin(np.bincount(st.y[st.y >= 0], minlength=2)))
        print(f"binary task: positive class for F1 = {pos} ({100 * np.mean(st.y[st.y >= 0] == pos):.1f}% of labelled nodes)")
    a.pos_class_used = pos
    y_t = torch.from_numpy(st.y).to(dev)
    e_lo, e_hi = st.e_lo.to(dev), st.e_hi.to(dev)
    val_all = torch.from_numpy(np.nonzero(st.val)[0]).to(dev)
    test_all = torch.from_numpy(np.nonzero(st.test)[0]).to(dev)
    labeled = torch.zeros(st.N, dtype=torch.bool, device=dev)
    labeled_np = np.zeros(st.N, bool)
    rng = np.random.RandomState(a.seed + 1)

    use_experts = a.pseudo != "off"                                  # experts only feed pseudo-labels
    names = a.experts.split(",")
    fg = FeatureGenerator(st, a, C, dev)
    condenser = CONDENSERS[a.condenser](a, dev)
    combiner = Combiner(names, a, dev)
    buf, knn, cond_model = ExpertBuffer(), KNNCache(), CondExpert(a, C, dev)
    cond_prev, version = None, 0
    cls_loss = torch.full((C,), float("nan"), device=dev)
    loss_ema, logs, last_eval = None, [], None
    fk = "f1_pos" if pos is not None else "f1_macro"                  # headline F1
    pc = lambda v: "nan" if v is None or v != v else f"{100 * v:.2f}"
    bar = tqdm(range(1, T + 1), desc="stream")
    for t in bar:
        t0 = time.time()
        tm = {}                                                       # seconds per phase (constraint: cheap steps)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        rec = dict(t=t, n=n_t, m=m_t)
        if n_t == n_prev:
            logs.append(rec)
            continue
        gv = GraphView(e_lo[:m_t], e_hi[:m_t], n_t)

        # ---- 1. features of the induced graph (labels <= t-1) ------------------------------------
        s0 = time.time()
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        H = fg.arrival(gv, n_prev, lab_idx, y_t[lab_idx])
        agg = gecc_aggregate(gv.A_hat, H, a.agg_alpha, a.agg_beta, a.agg_gamma, a.depth)
        version += 1
        tm["features"] = time.time() - s0

        # ---- 2. honest experts: labels <= t-1 and G~_{t-1} ----------------------------------------
        Pe1 = None
        if use_experts and lab_idx.numel() and cond_prev is not None:
            s0 = time.time()
            Pe1 = compute_experts(names, H, agg, gv, lab_idx, y_t[lab_idx], cond_prev, cond_model, knn, version, C, a)
            tm["experts_prequential"] = time.time() - s0

        # ---- 3. reveal + PREQUENTIAL loss (only nodes that arrived at t -> not seen by G~_{t-1}) ----
        rev = reveal_all(st, n_prev, n_t) if a.label_mode == "all" else \
            reveal(st, labeled_np, n_prev, n_t, a.k_labels, a.topup, rng)
        rev_t = torch.from_numpy(rev).to(dev)
        extra = 0
        if Pe1 is not None:
            fresh = rev_t[rev_t >= n_prev]
            if fresh.numel():
                yr = y_t[fresh]
                Pe_r = torch.stack([Pe1[n][fresh] for n in names], 1)           # [b,M,C]
                ar = torch.arange(fresh.numel(), device=dev)
                for j, n in enumerate(names):
                    nl = -Pe_r[ar, j, yr].clamp_min(1e-8).log()
                    rec[f"nll_{n}"] = nl.mean().item()
                    rec[f"acc_{n}"] = (Pe_r[:, j].argmax(1) == yr).float().mean().item()
                Pc = combiner.mix_stack(Pe_r)
                nl = -Pc[ar, yr].clamp_min(1e-8).log()
                loss_t = nl.mean().item()
                rec.update(preq_loss=loss_t, preq_acc=(Pc.argmax(1) == yr).float().mean().item())
                for c in yr.unique():
                    v = nl[yr == c].mean()
                    cls_loss[c] = v if torch.isnan(cls_loss[c]) else 0.7 * cls_loss[c] + 0.3 * v
                if loss_ema is not None:
                    excess = max(0.0, loss_t - loss_ema) / (loss_ema + 1e-6)
                    extra = int(math.ceil(a.restart_extra * min(1.0, excess))) if excess > 0.05 else 0
                loss_ema = loss_t if loss_ema is None else a.loss_ema * loss_ema + (1 - a.loss_ema) * loss_t
                buf.add(Pe_r, yr, t)
                combiner.refit(buf, t)

        # ---- 4. incorporate labels, refresh features, pseudo-labels with labels <= t -------------
        labeled[rev_t] = True
        labeled_np[rev] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        lab_y = y_t[lab_idx]
        if fg.changes_after_labels:
            s0 = time.time()
            H = fg.after_labels(gv, rev_t, lab_idx, lab_y)
            agg = gecc_aggregate(gv.A_hat, H, a.agg_alpha, a.agg_beta, a.agg_gamma, a.depth)
            version += 1
            tm["features"] += time.time() - s0
        yy = y_t[:n_t]
        elig = yy >= 0                                                   # False = unlabelled context node
        unl = ~labeled[:n_t] & elig
        test_t = test_all[test_all < n_t]
        val_t = val_all[val_all < n_t]
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(rev.size))
        if use_experts:
            s0 = time.time()
            Pe2 = compute_experts(names, H, agg, gv, lab_idx, lab_y, cond_prev, cond_model, knn, version, C, a)
            P = combiner.mix(Pe2)
            P[lab_idx] = F.one_hot(lab_y, C).float()
            tau = combiner.threshold(buf, t)
            tm["experts"] = time.time() - s0
            pred, conf = P.argmax(1), P.max(1).values
            sel = unl & (conf >= tau)
            # diagnostics (use ground truth; never fed back into the pipeline)
            rec.update(tau=tau, logT=combiner.logT, w={n: round(float(w), 3) for n, w in zip(names, combiner.w)},
                       pseudo_acc=(pred[unl] == yy[unl]).float().mean().item() if unl.any() else None,
                       pseudo_cov=sel.float().sum().item() / max(int(unl.sum()), 1),
                       pseudo_prec=(pred[sel] == yy[sel]).float().mean().item() if sel.any() else None,
                       stream_test_acc=(pred[test_t] == yy[test_t]).float().mean().item() if test_t.numel() else None)
            rec.update(pseudo_diagnostics(Pe2, conf, pred, sel, unl, yy, C, tau))
            if test_t.numel():
                sm = cls_metrics(pred[test_t], yy[test_t], C, pos)
                rec.update({f"stream_test_{k}": v for k, v in sm.items() if k != "acc"})
            if a.pseudo == "oracle":                                     # same nodes, true labels
                P = P.clone()
                P[sel] = F.one_hot(yy[sel], C).float()
                pred, conf = P.argmax(1), P.max(1).values
        else:                                                            # no pseudo-labels: only revealed labels
            P = torch.full((n_t, C), 1.0 / C, device=dev)
            P[lab_idx] = F.one_hot(lab_y, C).float()
            tau = 2.0                                                    # > 1: no unlabelled node passes
            pred, conf = P.argmax(1), P.max(1).values
            sel = torch.zeros(n_t, dtype=torch.bool, device=dev)
        rec["n_pseudo"] = int(sel.sum())

        # ---- 5. condensation -> G~_t (warm start from G~_{t-1}) -------------------------------------
        s0 = time.time()
        budget = a.n_syn if a.n_syn > 0 else max(int(a.reduction_rate * n_t), C * a.min_per_class)
        ctx = CondenseContext(agg, P, labeled[:n_t], tau, budget, cond_prev if a.warm_start else None,
                              cls_loss.clone(), extra, C, H=H, t=t, gv=gv, elig=elig,
                              snaps=lambda ts, n=n_t, g=gv, tt=t: [g if s == tt else GraphView(e_lo[:int(st.m_t[s])], e_hi[:int(st.m_t[s])], n) for s in ts])
        cg = condenser.condense(ctx)
        tm["condense"] = time.time() - s0
        if use_experts:                                                  # cond_gcn expert for the next step
            s0 = time.time()
            cond_model.fit(cg)
            tm["cond_expert_fit"] = time.time() - s0
        cond_prev = cg
        rec.update(n_syn=int(cg.feat.shape[0]), budget=budget, extra_restarts=extra)
        rec.update({k: v for k, v in cg.meta.items() if k.startswith(("dygc_", "bonsai_"))})

        # ---- 6. evaluation ------------------------------------------------------------------------
        if (t % a.eval_every == 0 or t == T) and test_t.numel():
            s0 = time.time()
            ev = eval_condensed(cg, H, gv.A_hat, yy, val_t, test_t, a, C, pos)
            tm["eval_condensed"] = time.time() - s0
            rec.update(n_test=int(test_t.numel()), cond_test_acc=ev["acc"][0], cond_test_std=ev["acc"][1])
            for k, (mu, sd) in ev.items():
                if k != "acc":
                    rec[f"cond_test_{k}"], rec[f"cond_test_{k}_std"] = mu, sd
            if a.baselines:
                s0 = time.time()
                fl = eval_full(H, gv.A_hat, yy, lab_idx, lab_y, None, val_t, test_t, a, C, pos)
                tm["full_gcn_labeled"] = time.time() - s0                # reference cost of training on the full G_t
                rec.update({f"full_labeled_{k}": v for k, v in fl.items()})
                if use_experts:
                    ps = sel.nonzero().squeeze(1)
                    idx2 = torch.cat([lab_idx, ps])
                    y2 = torch.cat([lab_y, pred[ps]])
                    w2 = torch.cat([torch.ones_like(lab_idx, dtype=torch.float) * a.w_lab, conf[ps]])
                    fp = eval_full(H, gv.A_hat, yy, idx2, y2, w2, val_t, test_t, a, C, pos)
                    rec.update({f"full_pseudo_{k}": v for k, v in fp.items()})
        rec["sec"] = time.time() - t0
        rec["time"] = {k: round(v, 3) for k, v in tm.items()}
        if dev.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
        logs.append(rec)
        bar.set_postfix(n=n_t, lab=rec["n_lab"], ps=rec["n_pseudo"], syn=rec["n_syn"],
                        acc=round(rec.get("cond_test_acc", float("nan")), 3))
        if "cond_test_acc" in rec:
            last_eval = rec
            print(f"\n[t={t}] n={n_t} labels={rec['n_lab']} pseudo={rec['n_pseudo']} syn={rec['n_syn']}/{budget} "
                  + (f"tau={tau:.2f} w={rec['w']} pseudo_prec={pc(rec['pseudo_prec'])} stream_test={pc(rec['stream_test_acc'])} "
                     if use_experts else "")
                  + f"G~ GCN test acc={100 * rec['cond_test_acc']:.2f}+-{100 * rec['cond_test_std']:.2f} "
                  f"macroF1={pc(rec['cond_test_f1_macro'])}"
                  + (f" F1(pos={pos})={pc(rec['cond_test_f1_pos'])} P={pc(rec['cond_test_prec_pos'])} "
                     f"R={pc(rec['cond_test_rec_pos'])}" if pos is not None else "")
                  + (f" | full(labels) acc={pc(rec['full_labeled_acc'])} {fk}={pc(rec['full_labeled_' + fk])}" if a.baselines else "")
                  + (f" full(pseudo) acc={pc(rec['full_pseudo_acc'])} {fk}={pc(rec['full_pseudo_' + fk])}"
                     if a.baselines and use_experts else "")
                  + f" | condense {tm['condense']:.1f}s" + (f" vs full GCN {tm['full_gcn_labeled']:.1f}s" if a.baselines else ""))
            _save(json_path, a, logs)
    summary = None
    if last_eval is not None:
        keys = [k for k in last_eval if k.startswith(("cond_test_", "full_", "stream_test_", "pseudo_", "pl_"))
                or k in ("t", "n", "n_lab", "n_pseudo", "n_syn", "budget", "n_test", "tau")]
        steps = [r for r in logs if "time" in r]
        evs = [r for r in logs if "cond_test_acc" in r]
        avg = {f"avg_{k}": float(np.nanmean([r[k] if r.get(k) is not None else np.nan for r in evs]))
               for k in ("cond_test_acc", "cond_test_f1_macro", "cond_test_f1_pos", "full_labeled_acc",
                         "full_labeled_f1_macro", "full_pseudo_acc", "pseudo_prec", "pseudo_cov") if any(k in r for r in evs)}
        summary = dict(final={k: last_eval[k] for k in keys}, mean_over_eval_steps=avg, eval_steps=[r["t"] for r in evs],
                       minutes=round((time.time() - T_start) / 60, 2),
                       mean_condense_sec=float(np.mean([r["time"].get("condense", 0) for r in steps])),
                       mean_step_sec=float(np.mean([r["sec"] for r in steps])),
                       mean_full_gcn_sec=float(np.mean([r["time"]["full_gcn_labeled"] for r in steps
                                                        if "full_gcn_labeled" in r["time"]])) if a.baselines else None)
    if a.save_cond and cond_prev is not None:
        torch.save(dict(feat=cond_prev.feat.cpu(), labels=cond_prev.labels.cpu(), mass=cond_prev.mass.cpu(),
                        adj=cond_prev.adj.cpu() if cond_prev.adj is not None else None,
                        target=cond_prev.target.cpu() if cond_prev.target is not None else None,
                        node_ids=cond_prev.meta.get("node_ids")),
                   os.path.join(a.out_dir, f"cond_{a.run_name}_final.pt"))
    _save(json_path, a, logs, summary)
    print(f"[done] {a.run_name}: {summary['minutes'] if summary else '?'} min -> {json_path}")
    return logs


if __name__ == "__main__":
    run(get_args())
