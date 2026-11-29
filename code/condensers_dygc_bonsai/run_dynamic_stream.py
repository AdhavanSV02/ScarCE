#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_dynamic_stream.py - run stream_dygc(_tiled).py OR stream_bonsai.py on DYNAMIC graph datasets
=================================================================================================
--base dygc   (default) wraps stream_dygc_tiled.py if present, else stream_dygc.py  (condenser default: gecc)
--base bonsai wraps stream_bonsai_tiled.py if present, else stream_bonsai.py     (condenser default: bonsai)

Keeps the experimental setting of stream_dygc_tiled.py untouched (class-stratified or temporal node
arrival, induced subgraph G_t, k labels / class / step revealed from the train pool, prequential
experts, GECC / DyGC condensation). It only (a) adds loaders for dynamic datasets that return the
script's RawGraph (x, y, edge_index, time) and (b) adds a "snapshot" arrival mode in which one
natural snapshot of the dataset == one stream step.

Put this file next to the base script(s).

Extra datasets
--------------
  elliptic      Kaggle/Elliptic raw CSVs, --custom_path <dir> with
                  elliptic_txs_features.csv, elliptic_txs_classes.csv, elliptic_txs_edgelist.csv
                49 natural snapshots, 165 features, illicit vs licit. Unlabeled ("unknown") txs are DROPPED
                (the pipeline needs a label for every node, used only for the pool / evaluation).
  dgraphfin     DGraph-Fin dgraphfin.npz, --custom_path <file>. node time = first incident edge
                timestamp (days). Background nodes (y in {2,3}) are DROPPED unless --keep_background.
  synth-dsbm    synthetic evolving SBM with class-prior drift + feature drift (no download, smoke test)
  bitcoin-alpha / bitcoin-otc / ogbn-arxiv / custom (npz with edge_index, y, [x], time) -> handled by
                the original loader (all of them carry time).

Extra flags (consumed here, everything else is forwarded to the base script's get_args)
  --base dygc|bonsai
  --snapshot_time   use the dataset's own discrete times as stream steps (sets T = #distinct times;
                    needs --arrival temporal, which is the default here for datasets with time)
  --keep_background (dgraphfin) keep background nodes as extra classes
  --synth_n / --synth_C / --synth_d / --synth_drift   (synth-dsbm)

Examples
--------
python run_dynamic_stream.py --dataset elliptic --custom_path ./data/elliptic --snapshot_time --condenser dygc --k_labels 1
python run_dynamic_stream.py --dataset ogbn-arxiv --T 100 --arrival strat_temporal --condenser gecc --eval_every 20
python run_dynamic_stream.py --dataset bitcoin-alpha --custom_path ./data/soc-sign-bitcoinalpha.csv --feat_mode fuse --arrival temporal
python run_dynamic_stream.py --dataset synth-dsbm --T 30 --condenser dygc --eval_every 10
python run_dynamic_stream.py --base bonsai --dataset elliptic --custom_path ./data/elliptic --snapshot_time --eval_every 7
python run_dynamic_stream.py --base bonsai --dataset synth-dsbm --T 30 --eval_every 10
"""
import argparse
import os
import sys

import numpy as np

import importlib

# --------------------------------------------------------------------------- extra CLI
_ex = argparse.ArgumentParser(add_help=False)
_ex.add_argument("--base", default="dygc", choices=["dygc", "bonsai"],
                 help="which streaming script to run: dygc -> stream_dygc(_tiled).py, bonsai -> stream_bonsai(_tiled).py")
_ex.add_argument("--snapshot_time", action="store_true")
_ex.add_argument("--keep_background", action="store_true")
_ex.add_argument("--unlabeled", default=None, choices=["context", "drop", "class"],
                 help="nodes without a label: context = keep them in the graph as unlabelled nodes (never labelled / "
                      "evaluated; needs a base script with SUPPORTS_UNLABELED), drop = remove them and their edges, "
                      "class = one extra class. Default: context for dblp/tmall, drop for elliptic (as before)")
_ex.add_argument("--keep_unlabeled", action="store_true", help="old name of --unlabeled class")
_ex.add_argument("--merge_time", type=int, default=1,
                 help="merge every k consecutive distinct node times into one (e.g. 10 for Tmall: 186 -> 19 steps)")
_ex.add_argument("--n_snapshots", type=int, default=0,
                 help=">0: group the distinct node times into this many consecutive, (nearly) equal-sized snapshots "
                      "(same value for every dataset -> identical stream length)")
_ex.add_argument("--feat_time", default="arrival", choices=["arrival", "last"],
                 help="time-varying features [T,N,D]: take each node's features at its arrival snapshot "
                      "(no future information, default) or at the last snapshot")
_ex.add_argument("--synth_n", type=int, default=6000)
_ex.add_argument("--synth_C", type=int, default=5)
_ex.add_argument("--synth_d", type=int, default=32)
_ex.add_argument("--synth_drift", type=float, default=1.0)
_SNAP = {"on": False}

_BASES = {"dygc": ("stream_dygc_tiled", "stream_dygc"), "bonsai": ("stream_bonsai_tiled", "stream_bonsai")}


def _import_base(name):
    """import the first available module of the chosen base script."""
    for mod in _BASES[name]:
        try:
            return importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name != mod:                     # the script exists but one of ITS imports is missing
                raise
    raise ModuleNotFoundError(f"none of {_BASES[name]} found next to run_dynamic_stream.py")


_NS, _REST = _ex.parse_known_args()
S = _import_base(_NS.base)
RawGraph = S.RawGraph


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


def load_dgraphfin(path, keep_bg):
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
    if not keep_bg:
        keep &= y <= 1
    ei, (x, y, first) = _induced(keep, ei, x, y, first)
    print(f"[dgraphfin] kept {len(y)} nodes, {ei.shape[1]} edges, classes={np.unique(y)}")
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
    Nodes without a label are dropped (Tmall) unless keep_unlabeled (-> extra class)."""
    f = lambda n: os.path.join(path, n)
    ef = next((f(n) for n in (f"{name}.txt", f"{name}.csv", "edges.txt") if os.path.exists(f(n))), None)
    if ef is None:
        raise FileNotFoundError(f"[{name}] no edge file {name}.txt in {path} (download: see colab notebook)")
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


_orig_load = S.load_graph


def load_graph(args):
    name = args.dataset.lower()
    _SNAP["on"] = bool(getattr(args, "snapshot_time", False))
    unl = args.unlabeled or ("class" if getattr(args, "keep_unlabeled", False) else
                             ("drop" if name == "elliptic" else "context"))
    if unl == "context" and not getattr(S, "SUPPORTS_UNLABELED", False):
        print(f"[unlabeled] {S.__name__}.py has no unlabelled-context support -> dropping unlabelled nodes "
              f"(use --base bonsai)")
        unl = "drop"
    if name == "elliptic":
        raw = load_elliptic(args.custom_path or os.path.join(args.data_root, "elliptic"), unl)
    elif name == "dgraphfin":
        raw = load_dgraphfin(args.custom_path or os.path.join(args.data_root, "dgraphfin.npz"), args.keep_background)
    elif name == "synth-dsbm":
        raw = load_synth(args)
    elif name in ("dblp", "tmall"):
        p = args.custom_path or os.path.join(args.data_root, name)
        if p.endswith(".npz"):
            raw = load_dygc_npz(p, args.feat_time)
        else:
            raw = load_temporal_edgelist(p, name, unl, args.feat_time)
    else:
        raw = _orig_load(args)
    if getattr(args, "merge_time", 1) > 1 and raw.time is not None:
        r = np.unique(raw.time, return_inverse=True)[1]
        raw.time = (r // args.merge_time).astype(np.float64)
        print(f"[merge_time] {r.max() + 1} distinct times merged into {len(np.unique(raw.time))} (k={args.merge_time})")
    if getattr(args, "n_snapshots", 0) > 0 and raw.time is not None:
        r = np.unique(raw.time, return_inverse=True)[1]
        n = r.max() + 1
        S_ = min(args.n_snapshots, n)
        raw.time = (r * S_ // n).astype(np.float64)                       # contiguous groups, sizes differ by <= 1
        print(f"[n_snapshots] {n} distinct times grouped into {S_} snapshots")
    if _SNAP["on"]:
        if raw.time is None:
            raise ValueError("--snapshot_time needs a dataset with node times")
        args.T = len(np.unique(raw.time))
        args.arrival = "temporal"
        print(f"[snapshot_time] T set to {args.T} natural snapshots")
    return raw


_orig_assign = S.assign_arrival


def assign_arrival(y, T, mode, tm, rng):
    """snapshot mode: step = dense rank of the node's own time (nodes of one natural snapshot arrive together)."""
    if _SNAP["on"] and mode == "temporal":
        _, rank = np.unique(tm, return_inverse=True)
        return rank.astype(np.int64) + 1
    return _orig_assign(y, T, mode, tm, rng)


S.load_graph = load_graph            # run() looks these up in the module namespace
S.assign_arrival = assign_arrival

if __name__ == "__main__":
    args = S.get_args(_REST)
    for k, v in vars(_NS).items():
        setattr(args, k, v)
    print(f"[run_dynamic_stream] base script: {S.__name__}.py  condenser: {args.condenser}")
    S.run(args)
