# -*- coding: utf-8 -*-
"""
bl_common.py - shared code of the multi-dataset baselines (bl1_condensation.py, bl2_features.py, bl3_pseudolabels.py)
=====================================================================================================================
Everything the three baselines must do IDENTICALLY lives here, so the protocol can never drift between them:
  datasets      ogbn-arxiv-real, ogbn-products, reddit, tmall (loaders of stream_egc.py / OGB / PyG; Tmall is
                downloaded by egc/run_settings.prepare). Every dataset returns the same pieces: features (or None),
                labels (-1 = context node), edges, node time (or None), official split (or None).
  stream        undirected edges without self-loops and duplicates; z-scored features; arrival:
                  time      sorted by node time, random order inside equal times (seeded), T equal blocks (arxiv-real)
                  snapshot  the distinct node times grouped into S contiguous snapshots, one step each (Tmall)
                  random    random order (seeded, label-free), T equal blocks (no node time: products, reddit)
                an edge arrives when its later node arrives; G_t = graph on the arrived nodes.
  split         per_period (default): 60 / 10 / 30 inside every (period, class) group, period = year (arxiv-real),
                snapshot (Tmall) or one period (no time); official: the dataset's own split (OGB).
  context nodes nodes without a label in the dataset (Tmall buyers): they stay in the graph and take part in every
                propagation (GECC aggregation, GCN message passing, FUSE, DeepWalk, label propagation), but are never
                labelled, split, trained on, pseudo-labelled, put into a condensed graph or scored.
  labels        k per class per step from the training split, newly arrived first, older ones as top-up.
  GECC          condensation with the dataset's coefficients; warm-up tuning (below).
  features      raw, FUSE (incremental), DeepWalk (warm start), FastRP, degree floor.
  measures      accuracy, micro-F1, macro-F1, fidelity, KL, timers, checkpoints, logs, summaries.

Warm-up tuning of GECC's propagation coefficients (causal, the same for every dataset)
  steps 1 .. t_w (t_w = ceil(warmup_frac * T), default 20 %): GECC uses the default coefficients (GECC's published
  preset where it exists, else stream_egc.py's default). At the end of step t_w a 27-point grid
  (gamma, alpha, beta) in {0.3,0.6,0.9} x {0.1,0.5,0.9} x {0,0.5,0.9} is scored using ONLY the graph, features and
  labels of step t_w and the arrived validation nodes (GECC from scratch, tune_runs GCNs on each condensed graph,
  validation accuracy). The best coefficients are used from step t_w + 1 on, for every method of the run; the
  condensed graphs are rebuilt from scratch at step t_w + 1. Results are reported for the steps after t_w (the
  warm-up steps are marked). The tuning time is recorded (time_tuning) and charged to the condensed graph.
  The result is cached in <results root>/tuned_presets.json, so the three baselines use identical values.
"""

import csv
import gc
import glob
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
EGC_DIRS = [HERE, os.path.join(os.path.dirname(HERE), "egc"), os.environ.get("EGC_DIR", "")]
EGC_DIR = next((d for d in EGC_DIRS if d and os.path.exists(os.path.join(d, "stream_egc.py"))), None)
if EGC_DIR is None:
    sys.exit("stream_egc.py not found: put it next to the baseline scripts or in ../egc (or set EGC_DIR)")
sys.path.insert(0, EGC_DIR)
import stream_egc as SE                                                        # noqa: E402
from stream_egc import (GCN, CondenseContext, CondensedGraph, GECCCondenser, GraphView, IncrementalFuse,  # noqa: E402
                        gecc_aggregate)

COMMON_VERSION = "2026-11-27a"   # budget_tag; from the 2026-11-24 Kaggle copy (--no_full, CSR, memory)

# =============================================================================
# 1. DATASETS: defaults of the stream protocol (any of them can be overridden on the command line)
# =============================================================================
#   arrival   time | snapshot | random      T: steps (snapshot: number of snapshots)      k: labels per class per step
#   r: budget of G~_t as a share of the arrived nodes      eval/select_every: defaults for the big graphs
#   experts:  experts of the ensemble (baseline 3); the exact kNN of 'ls' is impossible on ogbn-products
DATASETS = {
    "ogbn-arxiv-real": dict(arrival="time", T=100, k=1, preset="ogbn-arxiv-real", eval_every=1, select_every=1,
                            experts="lp,ls,cond_gcn,cond_proto"),
    "ogbn-products":   dict(arrival="random", T=100, k=1, preset="ogbn-products", eval_every=10, select_every=10,
                            experts="lp,cond_gcn,cond_proto"),
    "reddit":          dict(arrival="random", T=100, k=1, preset="reddit", eval_every=5, select_every=5,
                            experts="lp,ls,cond_gcn,cond_proto"),
    "tmall":           dict(arrival="snapshot", T=20, k=5, preset=None, r=0.01, eval_every=1, select_every=1,
                            experts="lp,ls,cond_gcn,cond_proto"),
}


def gecc_preset(name):
    """(alpha, beta, gamma, fuzziness, depth, reduction_rate) = GECC's published values or stream_egc's default."""
    cfg = DATASETS[name]
    pr = SE.PRESETS.get(cfg["preset"], SE.DEFAULT_PRESET) if cfg["preset"] else SE.DEFAULT_PRESET
    return dict(alpha=pr[0], beta=pr[1], gamma=pr[2], fuzziness=pr[3], depth=pr[4],
                reduction_rate=cfg.get("r", pr[5]), source="GECC preset" if cfg["preset"] else "stream_egc default")


def add_common_args(p, results_name):
    """the command-line options shared by the three baselines."""
    default_data = os.path.join(os.path.dirname(HERE), "egc", "data")
    p.add_argument("--datasets", default="ogbn-arxiv-real", help="comma list of: " + ", ".join(DATASETS))
    p.add_argument("--data", default=default_data if os.path.isdir(default_data) else os.path.join(HERE, "data"))
    p.add_argument("--results", default=os.path.join(HERE, "results", results_name))
    p.add_argument("--seeds", default="1")
    p.add_argument("--split", choices=["per_period", "per_year", "official"], default="per_period",
                   help="per_period: 60/10/30 inside every (period, class) group (per_year = the same); "
                        "official: the dataset's own split (OGB)")
    p.add_argument("--T", type=int, default=None, help="steps (default: the dataset's)")
    p.add_argument("--k_labels", type=int, default=None, help="labels per class per step (default: the dataset's)")
    p.add_argument("--topup", action=__import__("argparse").BooleanOptionalAction, default=True)
    p.add_argument("--reduction_rate", type=float, default=None, help="budget of G~_t (default: the dataset's)")
    p.add_argument("--warmup_frac", type=float, default=0.2, help="share of the steps used as warm-up for tuning")
    p.add_argument("--tune", action=__import__("argparse").BooleanOptionalAction, default=True,
                   help="tune GECC's coefficients at the end of the warm-up (--no-tune: keep the defaults)")
    p.add_argument("--tune_runs", type=int, default=1, help="GCNs per grid point in the tuning")
    p.add_argument("--tune_select_every", type=int, default=10, help="validation check every k epochs (tuning)")
    p.add_argument("--select", choices=["valid", "none"], default="valid")
    p.add_argument("--select_every", type=int, default=None, help="default: the dataset's")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--eval_runs", type=int, default=3)
    p.add_argument("--eval_every", type=int, default=None, help="default: the dataset's")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--full_device", choices=["auto", "gpu", "cpu"], default="auto",
                   help="where the full-graph GCN (the reference on G_t) is trained: auto = on the GPU, and on the CPU "
                        "if the GPU runs out of memory (ogbn-products); gpu = never fall back; cpu = always on the CPU")
    p.add_argument("--threads", type=int, default=0,
                   help="CPU threads used by PyTorch (0 = PyTorch's default, usually the number of physical cores)")
    p.add_argument("--list", action="store_true")


def finalize_args(a):
    a.datasets = [d.strip() for d in a.datasets.split(",") if d.strip()]
    bad = [d for d in a.datasets if d not in DATASETS]
    if bad:
        sys.exit(f"unknown dataset(s) {bad}; known: {list(DATASETS)}")
    a.seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    a.split = "per_period" if a.split == "per_year" else a.split
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    return a


def budget_tag(d):
    """'' at the dataset's default budget (so the names of the earlier runs stay valid), else '_r<budget>'."""
    if abs(d.reduction_rate - d.default_reduction_rate) < 1e-12:
        return ""
    return f"_r{d.reduction_rate:g}"


def dataset_args(a, name):
    """a copy of the arguments with the dataset's defaults filled in (T, k, r, eval/select_every, preset)."""
    cfg, pre = DATASETS[name], gecc_preset(name)
    d = SimpleNamespace(**vars(a))
    d.dataset = name
    d.arrival = cfg["arrival"]
    d.T = a.T or cfg["T"]
    d.k_labels = a.k_labels or cfg["k"]
    d.reduction_rate = a.reduction_rate or pre["reduction_rate"]
    d.default_reduction_rate = pre["reduction_rate"]
    d.eval_every = a.eval_every or cfg["eval_every"]
    d.select_every = a.select_every or cfg["select_every"]
    d.t_warmup = max(1, math.ceil(a.warmup_frac * d.T))
    d.gecc_default = dict(alpha=pre["alpha"], beta=pre["beta"], gamma=pre["gamma"])
    d.gecc_fixed = dict(fuzziness=pre["fuzziness"], depth=pre["depth"])
    d.gecc_default_source = pre["source"]
    return d


# =============================================================================
# 2. LOADING
# =============================================================================
@dataclass
class RawData:
    x: Optional[np.ndarray]           # [N, d] features or None (featureless)
    y: np.ndarray                     # [N] label, -1 = context node
    edge_index: np.ndarray            # [2, E]
    time: Optional[np.ndarray]        # [N] node time or None
    official: Optional[tuple] = None  # (train, valid, test) index arrays, or None
    note: str = ""


def load_dataset(name, data_root, log=print):
    if name == "ogbn-arxiv-real":
        from ogb.nodeproppred import PygNodePropPredDataset
        orig = torch.load
        torch.load = lambda *aa, **kw: orig(*aa, **{**kw, "weights_only": False})
        try:
            ds = PygNodePropPredDataset("ogbn-arxiv", root=data_root)
        finally:
            torch.load = orig
        d, sp = ds[0], ds.get_idx_split()
        return RawData(d.x.numpy().astype(np.float32), d.y.view(-1).numpy().astype(np.int64),
                       d.edge_index.numpy().astype(np.int64), d.node_year.view(-1).numpy().astype(np.float64),
                       (sp["train"].numpy(), sp["valid"].numpy(), sp["test"].numpy()), "OGB, time = publication year")
    if name == "ogbn-products":
        from ogb.nodeproppred import PygNodePropPredDataset
        orig = torch.load
        torch.load = lambda *aa, **kw: orig(*aa, **{**kw, "weights_only": False})
        try:
            ds = PygNodePropPredDataset("ogbn-products", root=data_root)
        finally:
            torch.load = orig
        d, sp = ds[0], ds.get_idx_split()
        return RawData(d.x.numpy().astype(np.float32), d.y.view(-1).numpy().astype(np.int64),
                       d.edge_index.numpy().astype(np.int64), None,
                       (sp["train"].numpy(), sp["valid"].numpy(), sp["test"].numpy()), "OGB, no node time")
    if name == "reddit":
        from torch_geometric.datasets import Reddit2
        d = Reddit2(os.path.join(data_root, "Reddit2"))[0]
        off = None
        if getattr(d, "train_mask", None) is not None:
            off = tuple(np.nonzero(m.numpy())[0] for m in (d.train_mask, d.val_mask, d.test_mask))
        return RawData(d.x.numpy().astype(np.float32), d.y.view(-1).numpy().astype(np.int64),
                       d.edge_index.numpy().astype(np.int64), None, off, "PyG Reddit2 (GraphSAINT), no node time")
    if name == "tmall":
        from run_settings import prepare                                          # downloads DBLP + Tmall once
        flags = prepare("tmall", data_root)
        if flags is None:
            sys.exit(f"Tmall files not found / not downloadable into {data_root}")
        rg = SE.load_temporal_edgelist(flags[1], "tmall", "context", "arrival")
        return RawData(rg.x, rg.y.astype(np.int64), rg.edge_index, rg.time, None,
                       "SpikeNet Tmall: buyers = context nodes, " + ("features from tmall.npy" if rg.x is not None
                                                                    else "no features (featureless)"))
    raise ValueError(name)


# =============================================================================
# 3. STREAM
# =============================================================================
@dataclass
class Stream:
    name: str
    N: int
    C: int
    T: int
    x: Optional[torch.Tensor]       # [N, d] z-scored, arrival order (None: featureless)
    y: np.ndarray                   # [N] class 0..C-1, -1 = context node, arrival order
    period: np.ndarray              # [N] split period (year / snapshot / 0)
    is_train: np.ndarray
    is_valid: np.ndarray
    is_test: np.ndarray
    is_context: np.ndarray
    step: np.ndarray                # [N] arrival step 1..T (ascending)
    n_t: np.ndarray
    m_t: np.ndarray
    e_lo: torch.Tensor
    e_hi: torch.Tensor
    stats: dict = field(default_factory=dict)


def split_per_period(y, period, seed, fractions=(0.6, 0.1, 0.3)):
    """60 / 10 / 30 inside every (period, class) group of the LABELLED nodes (context nodes are never split)."""
    rng = np.random.RandomState(seed + 7)
    train, valid, test = [], [], []
    for p_ in np.unique(period):
        for c in np.unique(y[(period == p_) & (y >= 0)]):
            group = np.nonzero((period == p_) & (y == c))[0]
            rng.shuffle(group)
            n = len(group)
            n_train = int(np.floor(fractions[0] * n + 0.5))
            n_valid = min(int(np.floor(fractions[1] * n + 0.5)), n - n_train)
            train.append(group[:n_train])
            valid.append(group[n_train:n_train + n_valid])
            test.append(group[n_train + n_valid:])
    return tuple(np.sort(np.concatenate(g)) if g else np.zeros(0, np.int64) for g in (train, valid, test))


def build_stream(raw, d, seed, log):
    N = len(raw.y)
    known = raw.y >= 0
    y = np.full(N, -1, np.int64)
    y[known] = np.unique(raw.y[known], return_inverse=True)[1]
    C = int(y.max()) + 1
    stats = dict(dataset=d.dataset, nodes=N, labelled=int(known.sum()), context=int((~known).sum()), classes=C,
                 note=raw.note)

    # --- edges: undirected, no self-loops, no duplicates ---------------------------------------------------
    src, dst = raw.edge_index
    loop = src == dst
    lo, hi = np.minimum(src, dst)[~loop], np.maximum(src, dst)[~loop]
    key = np.unique(lo.astype(np.int64) * N + hi)
    lo, hi = key // N, key % N
    stats.update(self_loops_removed=int(loop.sum()), duplicates_removed=int((~loop).sum() - len(key)),
                 undirected_edges=int(len(key)))

    # --- features: z-score every column (label-free) ---------------------------------------------------------
    x = None if raw.x is None else (raw.x - raw.x.mean(0)) / (raw.x.std(0) + 1e-8)

    # --- arrival ---------------------------------------------------------------------------------------------
    rng = np.random.RandomState(seed)
    tie = rng.rand(N)
    T = d.T
    if d.arrival == "time":
        order = np.lexsort((tie, raw.time))
        rank = np.empty(N, np.int64)
        rank[order] = np.arange(N)
        step_of = rank * T // N + 1
        period_of = raw.time
    elif d.arrival == "snapshot":
        distinct = np.unique(raw.time, return_inverse=True)[1]                       # rank of the node's time
        n_dist = distinct.max() + 1
        T = min(T, n_dist)
        step_of = distinct * T // n_dist + 1                                          # contiguous groups of times
        order = np.lexsort((tie, step_of))
        rank = np.empty(N, np.int64)
        rank[order] = np.arange(N)
        period_of = step_of
    else:                                                                             # random, label-free
        order = np.argsort(tie, kind="stable")
        rank = np.empty(N, np.int64)
        rank[order] = np.arange(N)
        step_of = rank * T // N + 1
        period_of = np.zeros(N)
    d.T = T

    # --- split ----------------------------------------------------------------------------------------------
    if d.split == "official" and raw.official is not None:
        tr, va, te = raw.official
    else:
        if d.split == "official":
            log(f"[data] {d.dataset} has no official split -> per_period split")
        tr, va, te = split_per_period(y, period_of, seed)
    new_id = rank
    masks = [np.zeros(N, bool) for _ in range(3)]
    for m, idx in zip(masks, (tr, va, te)):
        m[new_id[idx]] = True
    is_train, is_valid, is_test = (m_ & known[order] for m_ in masks)
    y, period, step = y[order], np.asarray(period_of)[order], step_of[order]
    is_context = y < 0

    # --- edge arrival: when the later node arrives -----------------------------------------------------------
    a_, b_ = new_id[lo], new_id[hi]
    e_lo, e_hi = np.minimum(a_, b_), np.maximum(a_, b_)
    srt = np.argsort(e_hi, kind="stable")
    e_lo, e_hi = e_lo[srt], e_hi[srt]
    n_t = np.searchsorted(step, np.arange(T + 1), side="right")
    m_t = np.searchsorted(e_hi, n_t, side="left")

    stats.update(arrival=d.arrival, T=T, split=d.split if not (d.split == "official" and raw.official is None)
                 else "per_period", train=int(is_train.sum()), valid=int(is_valid.sum()), test=int(is_test.sum()),
                 features=None if x is None else int(x.shape[1]),
                 first_step_with_valid=int(step[is_valid].min()) if is_valid.any() else None,
                 first_step_with_test=int(step[is_test].min()) if is_test.any() else None)
    log(f"[data] {d.dataset}: {N:,} nodes ({stats['context']:,} context), {C} classes, {stats['undirected_edges']:,} "
        f"edges, features {stats['features']}, arrival {d.arrival}, T={T}, split {stats['split']} "
        f"{stats['train']:,}/{stats['valid']:,}/{stats['test']:,}; valid from step {stats['first_step_with_valid']}, "
        f"test from step {stats['first_step_with_test']}")
    return Stream(d.dataset, N, C, T, None if x is None else torch.from_numpy(x[order].astype(np.float32)), y,
                  period, is_train, is_valid, is_test, is_context, step, n_t, m_t, torch.from_numpy(e_lo),
                  torch.from_numpy(e_hi), stats)


def to_device(st, device):
    """device copies used at every step."""
    st.y_dev = torch.from_numpy(np.where(st.y >= 0, st.y, 0)).to(device)        # -1 -> 0, never read for context
    st.is_train_dev, st.is_valid_dev, st.is_test_dev, st.is_context_dev = (
        torch.from_numpy(m).to(device) for m in (st.is_train, st.is_valid, st.is_test, st.is_context))
    st.x_dev = None if st.x is None else st.x.to(device)
    st.e_lo_dev, st.e_hi_dev = st.e_lo.to(device), st.e_hi.to(device)


class CsrGraphView(GraphView):
    """GraphView for CPU runs: the same normalised adjacency, stored as CSR instead of COO. PyTorch multiplies a COO
    matrix on ONE core but a CSR matrix with all cores (MKL), so every sparse product (GCN layers, GECC aggregation,
    label propagation, FUSE) runs several times faster on a multi-core CPU. Values are identical; only the summation
    order inside a product can differ (differences ~1e-7)."""

    @property
    def A_hat(self):
        if "A_hat_csr" not in self._c:
            self._c["A_hat_csr"] = GraphView.A_hat.fget(self).to_sparse_csr()
            self._c.pop("A_hat", None)
        return self._c["A_hat_csr"]

    def spmm_raw(self, S):
        if self.m == 0:
            return torch.zeros_like(S)
        if "A_raw_csr" not in self._c:
            row, col = torch.cat([self.lo, self.hi]), torch.cat([self.hi, self.lo])
            self._c["A_raw_csr"] = torch.sparse_coo_tensor(
                torch.stack([row, col]), torch.ones(row.numel(), device=self.dev), (self.n, self.n)
            ).coalesce().to_sparse_csr()
        return torch.sparse.mm(self._c["A_raw_csr"], S)


class CpuBuiltGraphView(GraphView):
    """GPU GraphView for very large graphs (ogbn-products): the normalised adjacency is built (concatenate, normalise,
    coalesce = sort) on the CPU and only the finished matrix is moved to the GPU, so the GPU never holds the temporary
    copies of the ~126 M entries. Same matrix as GraphView.A_hat; the build time is kept in _c["A_hat_build_sec"]."""

    @property
    def A_hat(self):
        if "A_hat" not in self._c:
            t0 = synced_clock(self.dev)
            cpu = torch.device("cpu")
            lo, hi, n = self.lo.to(cpu), self.hi.to(cpu), self.n
            ar = torch.arange(n)
            row, col = torch.cat([lo, hi, ar]), torch.cat([hi, lo, ar])
            deg = torch.zeros(n)
            if lo.numel():
                one = torch.ones(lo.numel())
                deg.index_add_(0, lo, one)
                deg.index_add_(0, hi, one)
            dinv = (deg + 1).pow(-0.5)
            A = torch.sparse_coo_tensor(torch.stack([row, col]), dinv[row] * dinv[col], (n, n)).coalesce()
            del row, col, lo, hi
            if GPU_CSR["on"]:                                   # CSR: half the index memory, no per-product conversion
                A = A.to_sparse_csr()
            self._c["A_hat"] = A.to(self.dev)
            del A
            gc.collect()
            self._c["A_hat_build_sec"] = synced_clock(self.dev) - t0
        return self._c["A_hat"]

    def spmm_raw(self, S):
        """A @ S (no self loops); the unnormalised adjacency is also built on the CPU (and stored as CSR with
        GPU_CSR), so the GPU never holds the coalesce temporaries."""
        if self.m == 0:
            return torch.zeros_like(S)
        if "A_raw" not in self._c:
            cpu = torch.device("cpu")
            lo, hi = self.lo.to(cpu), self.hi.to(cpu)
            row, col = torch.cat([lo, hi]), torch.cat([hi, lo])
            A = torch.sparse_coo_tensor(torch.stack([row, col]), torch.ones(row.numel()), (self.n, self.n)).coalesce()
            del row, col, lo, hi
            if GPU_CSR["on"]:
                A = A.to_sparse_csr()
            self._c["A_raw"] = A.to(self.dev)
            del A
            gc.collect()
        return torch.sparse.mm(self._c["A_raw"], S)

    @property
    def csr(self):
        """(rowptr, col) for the random walks, built on the CPU."""
        if "csr" not in self._c:
            cpu = torch.device("cpu")
            lo, hi = self.lo.to(cpu), self.hi.to(cpu)
            row, col = torch.cat([lo, hi]), torch.cat([hi, lo])
            o = torch.argsort(row)
            col = col[o]
            rowptr = torch.zeros(self.n + 1, dtype=torch.long)
            rowptr[1:] = torch.cumsum(torch.bincount(row, minlength=self.n), 0)
            del row, o, lo, hi
            self._c["csr"] = (rowptr.to(self.dev), col.to(self.dev))
            del rowptr, col
            gc.collect()
        return self._c["csr"]


GPU_CSR = {"on": False}              # set by --no_full runs: big-graph adjacencies kept as CSR on the GPU (no autograd
                                     # through them is needed there: no full-graph GCN is trained)


BIG_GRAPH_NODES = 1_000_000          # above this, the GPU adjacency is built on the CPU (CpuBuiltGraphView)


def graph_at(st, t):
    n, m = int(st.n_t[t]), int(st.m_t[t])
    lo, hi = st.e_lo_dev[:m], st.e_hi_dev[:m]
    if lo.device.type == "cpu":
        return CsrGraphView(lo, hi, n)
    return CpuBuiltGraphView(lo, hi, n) if n > BIG_GRAPH_NODES else GraphView(lo, hi, n)


def free_step_memory(device):
    """call at the start of a step, after dropping the previous step's references: returns cached GPU blocks."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# =============================================================================
# 4. LABELS
# =============================================================================
def reveal_scarce(st, labeled_np, n_prev, n_t, k, topup, rng):
    """k labels per class from the TRAINING nodes: newly arrived first, older unlabelled ones as top-up."""
    new = np.arange(n_prev, n_t)[st.is_train[n_prev:n_t]]
    old = np.nonzero(st.is_train[:n_prev] & ~labeled_np[:n_prev])[0]
    picks = []
    for c in range(st.C):
        cand = new[st.y[new] == c]
        if len(cand) >= k:
            pick = rng.choice(cand, k, replace=False)
        else:
            pick = cand
            if topup:
                older = old[st.y[old] == c]
                if len(older):
                    pick = np.concatenate([cand, rng.choice(older, min(k - len(cand), len(older)), replace=False)])
        picks.append(pick)
    return np.concatenate(picks).astype(np.int64)


def node_groups(st, n_t, labeled, select):
    """the scoring groups at a step (context nodes are never in any group)."""
    dev = labeled.device
    arrived = torch.arange(n_t, device=dev)
    unl = ~labeled[:n_t] & ~st.is_context_dev[:n_t]
    used_for_selection = st.is_valid_dev[:n_t] if select == "valid" else torch.zeros_like(unl)
    main = unl & ~used_for_selection
    return unl, main, dict(unlab=arrived[main], unlab_train=arrived[unl & st.is_train_dev[:n_t]],
                           valid=arrived[st.is_valid_dev[:n_t]], test=arrived[st.is_test_dev[:n_t]])


# =============================================================================
# 5. MEASURES, TIMERS, TRAINING
# =============================================================================
def classification_scores(pred, true, C):
    if true.numel() == 0:
        return dict(acc=None, micro_f1=None, macro_f1=None)
    tp = torch.bincount(true[pred == true], minlength=C).float()
    n_pred = torch.bincount(pred, minlength=C).float()
    n_true = torch.bincount(true, minlength=C).float()
    fp, fn = n_pred - tp, n_true - tp
    micro = (2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())).item()
    f1 = 2 * tp / (n_pred + n_true).clamp_min(1e-12)
    return dict(acc=(pred == true).float().mean().item(), micro_f1=micro, macro_f1=f1[n_true > 0].mean().item())


def fidelity_scores(prob_model, prob_ref):
    if prob_model.shape[0] == 0:
        return dict(fid=None, kl=None)
    p, q = prob_ref.clamp_min(1e-8), prob_model.clamp_min(1e-8)
    return dict(fid=(prob_model.argmax(1) == prob_ref.argmax(1)).float().mean().item(),
                kl=(p * (p.log() - q.log())).sum(1).mean().item())


def score_into(rec, name, prob, pred, y, groups, C, prob_ref=None, fid_groups=("unlab", "test")):
    for g, idx in groups.items():
        for k, v in classification_scores(pred[idx], y[idx], C).items():
            rec[f"{name}_{g}_{k}"] = v
        if prob_ref is not None and g in fid_groups:
            for k, v in fidelity_scores(prob[idx], prob_ref[idx]).items():
                rec[f"{name}_{g}_{k}"] = v


def mean_std(values):
    vals = [v for v in values if v is not None]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)


def megabytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors if t is not None) / 2 ** 20


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def synced_clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def train_gcn_timed(model, x, adj, y, idx, w, a, device, select=None, select_every=None):
    """Adam + (weighted) cross-entropy for a.epochs epochs; with `select` the best checked epoch is kept."""
    every = select_every or a.select_every
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    train_sec = select_sec = 0.0
    best, best_state = -1.0, None
    for epoch in range(1, a.epochs + 1):
        t0 = synced_clock(device)
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        if idx is not None:
            out = out[idx]
        loss = F.cross_entropy(out, y, reduction="none")
        loss = (loss * w).sum() / w.sum() if w is not None else loss.mean()
        loss.backward()
        opt.step()
        t1 = synced_clock(device)
        train_sec += t1 - t0
        if select is not None and (epoch % every == 0 or epoch == a.epochs):
            model.eval()
            with torch.no_grad():
                score = select(model)
            if score > best:
                best, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
            select_sec += synced_clock(device) - t1
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(train=train_sec, select=select_sec, best_valid=best if select is not None else None)


@torch.no_grad()
def predict_timed(model, H, A_hat, device):
    model.eval()
    t0 = synced_clock(device)
    prob = F.softmax(model(H, A_hat), 1)
    pred = prob.argmax(1)
    return prob, pred, synced_clock(device) - t0


class Selector:
    """validation accuracy of a model on G_t (used to keep the best epoch); can be rebuilt on another device."""

    def __init__(self, H, A_hat, y, valid_idx):
        self.H, self.A, self.y, self.valid = H, A_hat, y, valid_idx

    def __call__(self, model):
        return (model(self.H, self.A)[self.valid].argmax(1) == self.y[self.valid]).float().mean().item()

    def on(self, H, A_hat):
        dev = H.device
        return Selector(H, A_hat, self.y.to(dev), self.valid.to(dev))


def make_selector(a, H, A_hat, y, valid_idx):
    if a.select == "none" or valid_idx.numel() == 0:
        return None
    return Selector(H, A_hat, y, valid_idx)


def train_condensed_gcns(cg, H, gv, select, seed, a, C, device):
    """eval_runs GCNs on a condensed graph (identity adjacency, as GECC); returns [(prob, pred)], times, models."""
    out, times, models = [], [], []
    for r in range(a.eval_runs):
        seed_everything(seed + 100 + r)
        model = GCN(H.shape[1], a.hidden, C).to(device)
        tc = train_gcn_timed(model, cg.feat, cg.adj, cg.labels, None, None, a, device, select)
        prob, pred, tp = predict_timed(model, H, gv.A_hat, device)
        out.append((prob, pred))
        times.append(dict(train=tc["train"], select=tc["select"], predict=tp))
        models.append(model)
    return out, times, models


def score_runs(rec, name, probs, times, y, groups, C, prob_ref=None, fid_groups=("unlab", "test")):
    """mean (and std) over the eval_runs GCNs; times averaged per GCN."""
    runs = []
    for prob, pred in probs:
        one = {}
        score_into(one, name, prob, pred, y, groups, C, prob_ref, fid_groups)
        runs.append(one)
    for k in runs[0]:
        rec[k], sd = mean_std([r[k] for r in runs])
        if k.endswith(("_acc", "_macro_f1", "_micro_f1")):
            rec[k + "_std"] = sd
    for part in ("train", "select", "predict"):
        rec[f"time_{name}_{part}"] = mean_std([t[part] for t in times])[0]


_FULL_GPU_OOM = {"n": float("inf")}         # smallest G_t on which the full-graph GCN ran out of GPU memory


def train_full_gcn(st, gv, H, lab_idx, select, seed, a, device, extra_idx=None, extra_y=None, extra_w=None):
    """GCN on the whole G_t with the revealed labels (+ optional pseudo-labels with weights)."""
    if extra_idx is None or extra_idx.numel() == 0:
        idx, yl, w = lab_idx, st.y_dev[lab_idx], None
    else:
        idx = torch.cat([lab_idx, extra_idx])
        yl = torch.cat([st.y_dev[lab_idx], extra_y])
        w = torch.cat([torch.full((lab_idx.numel(),), 3.0, device=device), extra_w])
    mode = getattr(a, "full_device", "auto")
    if device.type == "cuda" and mode != "cpu" and (mode == "gpu" or gv.n < _FULL_GPU_OOM["n"]):
        try:
            gc.collect()
            torch.cuda.empty_cache()                          # hand cached blocks back before the big training
            seed_everything(seed + 200)
            model = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
            tf = train_gcn_timed(model, H, gv.A_hat, yl, idx, w, a, device, select)
            prob, pred, tp = predict_timed(model, H, gv.A_hat, device)
            tf["device"] = "gpu"
            return prob, pred, tf, tp, model
        except torch.cuda.OutOfMemoryError:
            if mode == "gpu":
                raise
        model = None                                          # outside the except: the traceback (and its tensors)
        gc.collect()                                          # is released only after the except block ends
        torch.cuda.empty_cache()
        _FULL_GPU_OOM["n"] = min(_FULL_GPU_OOM["n"], gv.n)    # graphs this large go straight to the CPU from now on
        print(f"[full GCN] GPU out of memory on G_t with {gv.n:,} nodes -> training the full-graph GCN on the CPU "
                  f"({torch.get_num_threads()} threads)", flush=True)
    # CPU: the same model, data and selection rule; adjacency as CSR (multi-threaded sparse products), cached per step
    cpu = torch.device("cpu")
    if "A_hat_cpu_csr" not in gv._c:
        gv._c["A_hat_cpu_csr"] = gv.A_hat.detach().to(cpu).coalesce().to_sparse_csr() \
            if gv.A_hat.layout == torch.sparse_coo else gv.A_hat.detach().to(cpu)
    A_c, H_c = gv._c["A_hat_cpu_csr"], H.detach().to(cpu)
    sel_c = select.on(H_c, A_c) if select is not None else None
    seed_everything(seed + 200)
    model = GCN(H.shape[1], a.hidden, st.C, dropout=0.5)
    tf = train_gcn_timed(model, H_c, A_c, yl.to(cpu), idx.to(cpu), None if w is None else w.to(cpu), a, cpu, sel_c)
    prob, pred, tp = predict_timed(model, H_c, A_c, cpu)
    tf["device"] = "cpu"
    del H_c, sel_c
    return prob.to(device), pred.to(device), tf, tp, model


# =============================================================================
# 6. GECC
# =============================================================================
GECC_BASE = dict(soft_membership=True, min_soft=0.25, conf_pow=1.0, w_lab=3.0, loss_kappa=0.0, min_per_class=1,
                 restarts=3, kmeans_iters=20, balance_alpha=0.1)


def aggregate(gv, X, coef, d, device):
    t0 = synced_clock(device)
    agg = gecc_aggregate(gv.A_hat, X, coef["alpha"], coef["beta"], coef["gamma"], d.gecc_fixed["depth"])
    return agg, synced_clock(device) - t0


def condense(st, t, gv, agg, labeled, d, device, prev=None, P=None, tau=2.0, elig=None, H=None):
    """GECC condensed graph of G_t. P / tau / elig = pseudo-labels (None: revealed labels only). Context nodes are
    never eligible. Returns (G~_t, budget, seconds of the clustering)."""
    n_t = gv.n
    lab = labeled[:n_t]
    if P is None:
        P = torch.full((n_t, st.C), 1.0 / st.C, device=device)
        lab_idx = lab.nonzero().squeeze(1)
        P[lab_idx] = F.one_hot(st.y_dev[lab_idx], st.C).float()
    not_context = ~st.is_context_dev[:n_t]
    elig = not_context if elig is None else (elig & not_context)
    budget = max(int(d.reduction_rate * n_t), st.C)
    gargs = SimpleNamespace(**GECC_BASE, fuzziness=d.gecc_fixed["fuzziness"])
    t0 = synced_clock(device)
    ctx = CondenseContext(agg=agg, P=P, lab_mask=lab, tau=tau, budget=budget, prev=prev,
                          cls_loss=torch.full((st.C,), float("nan"), device=device), extra_restarts=0, C=st.C,
                          H=H if H is not None else agg, t=t, gv=gv, elig=elig)
    cg = GECCCondenser(gargs, device).condense(ctx)
    return cg, budget, synced_clock(device) - t0


def coefficients_at(t, d, tuned):
    """GECC coefficients used at step t: defaults during the warm-up, the tuned ones afterwards."""
    return tuned["coef"] if (tuned is not None and t > d.t_warmup) else d.gecc_default


# =============================================================================
# 7. WARM-UP TUNING
# =============================================================================
GRID = [dict(gamma=g, alpha=al, beta=be) for g in (0.3, 0.6, 0.9) for al in (0.1, 0.5, 0.9) for be in (0.0, 0.5, 0.9)]


def tune_key(d, seed, source):
    return f"{d.dataset}|{d.split}|s{seed}|{source}|k{d.k_labels}|T{d.T}|r{d.reduction_rate}|tw{d.t_warmup}"


def tune_cache_path(d):
    return os.path.join(os.path.dirname(os.path.abspath(d.results)), "tuned_presets.json")


def tune_gecc(st, t, gv, X, labeled, d, seed, source, device, log):
    """the 27-point grid at the end of the warm-up (step t), using only the data of step t and the arrived
    validation nodes. Cached, so all baselines of the same dataset / seed / feature source use identical values."""
    path, key = tune_cache_path(d), tune_key(d, seed, source)
    cache = json.load(open(path)) if os.path.exists(path) else {}
    if key in cache:
        log(f"[tune] {key}: cached -> {cache[key]['coef']}")
        return dict(cache[key], cached=True)
    n_t = gv.n
    valid_idx = torch.arange(n_t, device=device)[st.is_valid_dev[:n_t]]
    if not d.tune or valid_idx.numel() == 0:
        res = dict(coef=d.gecc_default, seconds=0.0, grid=[],
                   reason="tuning off" if not d.tune else "no validation node in the warm-up")
        log(f"[tune] {key}: {res['reason']} -> keep {d.gecc_default}")
        return dict(res, cached=False)
    y = st.y_dev[:n_t]
    tsel = SimpleNamespace(**vars(d))
    tsel.select_every = d.tune_select_every
    t_start, grid = time.time(), []
    for coef in GRID:
        agg, _ = aggregate(gv, X, coef, d, device)
        cg, _, _ = condense(st, t, gv, agg, labeled, d, device)
        scores = []
        for r in range(d.tune_runs):
            seed_everything(seed + 300 + r)
            model = GCN(X.shape[1], d.hidden, st.C).to(device)
            sel = lambda m: (m(X, gv.A_hat)[valid_idx].argmax(1) == y[valid_idx]).float().mean().item()
            tr = train_gcn_timed(model, cg.feat, cg.adj, cg.labels, None, None, tsel, device, sel, d.tune_select_every)
            scores.append(tr["best_valid"])
        grid.append(dict(coef, score=float(np.mean(scores))))
    best = max(grid, key=lambda g: g["score"])
    res = dict(coef=dict(alpha=best["alpha"], beta=best["beta"], gamma=best["gamma"]), seconds=time.time() - t_start,
               grid=grid, step=t, metric="valid_acc", n_valid=int(valid_idx.numel()))
    cache = json.load(open(path)) if os.path.exists(path) else {}
    cache[key] = res
    tmp = path + ".tmp"
    json.dump(cache, open(tmp, "w"), indent=1)
    os.replace(tmp, path)
    default = next((g["score"] for g in grid if all(abs(g[k] - d.gecc_default[k]) < 1e-9 for k in ("alpha", "beta", "gamma"))), None)
    log(f"[tune] {key}: best {res['coef']} (valid acc {best['score']:.4f}; default coefficients "
        f"{'%.4f' % default if default is not None else 'not in the grid'}) in {res['seconds']:.1f}s")
    return dict(res, cached=False)


# =============================================================================
# 8. FEATURE SOURCES (same interface: before_reveal() and features() at every step; state() / load())
# =============================================================================
def zscore(X):
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


FUSE_ARGS = SimpleNamespace(fuse_dim=150, fuse_eta=0.05, fuse_lam_sup=1.0, fuse_lam_semi=2.0, fuse_mod_w=1.0,
                            fuse_iters_first=60, fuse_iters=20, fuse_iters_labels=10, fuse_walks=10, fuse_walk_len=5,
                            fuse_attn_tau=0.5)


class RawSource:
    name, uses_labels = "raw", False

    def __init__(self, st, d, device, seed):
        if st.x_dev is None:
            raise ValueError(f"{st.name} has no raw features")
        self.st = st

    def before_reveal(self, gv, n_prev, lab_idx, lab_y):
        return 0.0

    def features(self, gv, n_prev, new_lab, lab_idx, lab_y):
        return self.st.x_dev[:gv.n]

    def state(self):
        return None

    def load(self, s):
        pass


class FuseSource:
    """FUSE, incremental (stream_egc.IncrementalFuse): new nodes arrive with the labels up to t-1, then the newly
    revealed labels are added. Context nodes take part (unlabelled)."""
    name, uses_labels = "fuse", True

    def __init__(self, st, d, device, seed):
        self.f = IncrementalFuse(FUSE_ARGS.fuse_dim, st.C, FUSE_ARGS, device)
        self.device = device

    def before_reveal(self, gv, n_prev, lab_idx, lab_y):
        t0 = synced_clock(self.device)
        self.f.on_arrival(gv, n_prev, lab_idx, lab_y)
        return synced_clock(self.device) - t0

    def features(self, gv, n_prev, new_lab, lab_idx, lab_y):
        self.f.on_labels(gv, new_lab, lab_idx, lab_y)
        return zscore(self.f.S[:gv.n])

    def state(self):
        return None if self.f.S is None else self.f.S.cpu()

    def load(self, s):
        if s is not None:
            self.f.S = s.to(self.device)


def random_walks(gv, start, length):
    rowptr, col = gv.csr
    deg = rowptr[1:] - rowptr[:-1]
    cur, walk = start, [start]
    for _ in range(length - 1):
        dg = deg[cur]
        off = (torch.rand(cur.shape, device=cur.device) * dg).long()
        nxt = col[(rowptr[cur] + off).clamp(max=max(col.numel() - 1, 0))] if col.numel() else cur
        cur = torch.where(dg > 0, nxt, cur)
        walk.append(cur)
    return torch.stack(walk, 1)


class DeepWalkSource:
    """DeepWalk with warm start (walks from the new nodes and the old nodes linked to them; skip-gram with negative
    sampling; a fresh SparseAdam every step). 128-d, 10 walks of length 20, window 5, 5 negatives by default."""
    name, uses_labels = "deepwalk", False
    dim, walks, walk_len, window, neg, epochs, epochs_first, lr, batch = 128, 10, 20, 5, 5, 1, 5, 0.01, 65536

    def __init__(self, st, d, device, seed):
        self.device = device
        self.emb_in = torch.nn.Embedding(st.N, self.dim, sparse=True).to(device)
        self.emb_out = torch.nn.Embedding(st.N, self.dim, sparse=True).to(device)
        torch.nn.init.uniform_(self.emb_in.weight, -0.5 / self.dim, 0.5 / self.dim)
        torch.nn.init.zeros_(self.emb_out.weight)

    def before_reveal(self, gv, n_prev, lab_idx, lab_y):
        return 0.0

    def features(self, gv, n_prev, new_lab, lab_idx, lab_y):
        n = gv.n
        if n_prev == 0:
            sources, epochs = torch.arange(n, device=self.device), self.epochs_first
        else:
            touched = gv.lo[(gv.hi >= n_prev) & (gv.lo < n_prev)]
            sources, epochs = torch.cat([torch.arange(n_prev, n, device=self.device), torch.unique(touched)]), self.epochs
        noise = (gv.deg[:n] + 1).pow(0.75)
        opt = torch.optim.SparseAdam(list(self.emb_in.parameters()) + list(self.emb_out.parameters()), lr=self.lr)
        chunk = max(1, 200_000 // self.walk_len)
        for _ in range(epochs):
            starts = sources.repeat(self.walks)
            starts = starts[torch.randperm(starts.numel(), device=self.device)]
            for s in range(0, starts.numel(), chunk):
                w = random_walks(gv, starts[s:s + chunk], self.walk_len)
                cs, xs = [], []
                for off in range(1, self.window + 1):
                    if off >= w.shape[1]:
                        break
                    u, v = w[:, :-off].reshape(-1), w[:, off:].reshape(-1)
                    cs += [u, v]
                    xs += [v, u]
                centre, context = torch.cat(cs), torch.cat(xs)
                keep = centre != context
                centre, context = centre[keep], context[keep]
                perm = torch.randperm(centre.numel(), device=self.device)
                for b in range(0, perm.numel(), self.batch):
                    idx = perm[b:b + self.batch]
                    c_, x_ = centre[idx], context[idx]
                    negs = torch.multinomial(noise, c_.numel() * self.neg, replacement=True).view(-1, self.neg)
                    u = self.emb_in(c_)
                    pos = (u * self.emb_out(x_)).sum(1)
                    ng = torch.bmm(self.emb_out(negs), u.unsqueeze(2)).squeeze(2)
                    loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-ng).sum(1).mean())
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
        return zscore(self.emb_in.weight[:n].detach())

    def state(self):
        return dict(emb_in=self.emb_in.weight.detach().cpu(), emb_out=self.emb_out.weight.detach().cpu())

    def load(self, s):
        if s is not None:
            with torch.no_grad():
                self.emb_in.weight.copy_(s["emb_in"].to(self.device))
                self.emb_out.weight.copy_(s["emb_out"].to(self.device))


class FastRPSource:
    """FastRP (fastrp.py of github.com/GTmac/FastRP): M = D^-1 A; very sparse random projection (density 1/sqrt(N),
    rows scaled by deg^alpha); weighted sum of the row-normalised M^k R, k = 1..4 (weights 0,0,1,6.67, alpha -0.64);
    columns standardised. 128-d. R is drawn once per node (seeded)."""
    name, uses_labels = "fastrp", False
    dim, weights, alpha = 128, (0.0, 0.0, 1.0, 6.67), -0.64

    def __init__(self, st, d, device, seed):
        g = torch.Generator().manual_seed(seed + 23)
        mask = torch.rand(st.N, self.dim, generator=g) < 1.0 / math.sqrt(st.N)
        sign = torch.where(torch.rand(st.N, self.dim, generator=g) < 0.5, -1.0, 1.0)
        self.R = (mask * sign).to(device)

    def before_reveal(self, gv, n_prev, lab_idx, lab_y):
        return 0.0

    def features(self, gv, n_prev, new_lab, lab_idx, lab_y):
        n, deg = gv.n, gv.deg[:gv.n]
        R = self.R[:n] * deg.clamp_min(1).pow(self.alpha)[:, None]
        inv = torch.where(deg > 0, 1.0 / deg.clamp_min(1), torch.zeros_like(deg))[:, None]
        U, out = R, torch.zeros_like(R)
        for w in self.weights:
            U = inv * gv.spmm_raw(U)
            if w:
                out += w * F.normalize(U, dim=1)
        return zscore(out)

    def state(self):
        return None

    def load(self, s):
        pass


class DegreeSource:
    """trivial floor: log(1+deg), log(1+sum of neighbour degrees), log(1+mean neighbour degree), log(n PageRank)."""
    name, uses_labels = "degree", False

    def __init__(self, st, d, device, seed):
        pass

    def before_reveal(self, gv, n_prev, lab_idx, lab_y):
        return 0.0

    def features(self, gv, n_prev, new_lab, lab_idx, lab_y):
        n, deg = gv.n, gv.deg[:gv.n]
        s = gv.spmm_raw(deg[:, None]).squeeze(1)
        inv = torch.where(deg > 0, 1.0 / deg.clamp_min(1), torch.zeros_like(deg))[:, None]
        pr = torch.full((n, 1), 1.0 / n, device=deg.device)
        for _ in range(20):
            pr = 0.85 * (gv.spmm_raw(pr * inv) + pr[deg == 0].sum() / n) + 0.15 / n
        return zscore(torch.stack([torch.log1p(deg), torch.log1p(s), torch.log1p(s / deg.clamp_min(1)),
                                   torch.log(n * pr.squeeze(1) + 1e-12)], 1))

    def state(self):
        return None

    def load(self, s):
        pass


SOURCES = dict(raw=RawSource, fuse=FuseSource, deepwalk=DeepWalkSource, fastrp=FastRPSource, degree=DegreeSource)


def input_source_name(st, requested):
    """'auto': raw features if the dataset has them, else FUSE (the pipeline's featureless mode)."""
    if requested == "auto":
        return "raw" if st.x is not None else "fuse"
    if requested == "raw" and st.x is None:
        sys.exit(f"{st.name} has no raw features: use --features fuse (or auto)")
    return requested


# =============================================================================
# 9. FILES, CHECKPOINTS, LOGS, SUMMARIES
# =============================================================================
def make_logger(path):
    log = logging.getLogger(path)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s  %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(path, mode="a"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def run_files(out, name):
    p = dict(config=f"config_{name}.json", steps=f"steps_{name}.jsonl", state=f"state_{name}.pt",
             summary=f"summary_{name}.json", log=f"log_{name}.txt", done="DONE")
    return {k: os.path.join(out, f) for k, f in p.items()}


def read_steps(path, last_t=None):
    if not os.path.exists(path):
        return []
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if last_t is not None:
        kept = [r for r in rows if r["t"] <= last_t]
        if len(kept) != len(rows):
            with open(path, "w") as fh:
                fh.writelines(json.dumps(r) + "\n" for r in kept)
        rows = kept
    return rows


def status(results, name):
    d = os.path.join(results, name)
    if not os.path.isdir(d):
        return "todo"
    p = run_files(d, name)
    if os.path.exists(p["done"]):
        return "DONE"
    if os.path.exists(p["state"]):
        return f"partial ({len(read_steps(p['steps']))} steps done)"
    return "todo"


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def cg_state(cg):
    return None if cg is None else dict(feat=cg.feat.cpu(), labels=cg.labels.cpu(), mass=cg.mass.cpu())


def cg_load(s, device):
    return None if s is None else CondensedGraph(s["feat"].to(device), s["labels"].to(device), s["mass"].to(device))


def save_state(path, state):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def check_config(paths, a, keys, log):
    """stop instead of mixing a run folder made with other arguments."""
    if os.path.exists(paths["config"]):
        old = json.load(open(paths["config"]))["args"]
        diff = {k: (old.get(k), getattr(a, k, None)) for k in keys if old.get(k) != getattr(a, k, None)}
        if diff:
            log.info(f"[stop] run folder made with other arguments {diff}; use another --results folder")
            sys.exit(2)


def write_config(paths, d, st, extra):
    args = {k: v for k, v in vars(d).items() if k not in ("seeds", "datasets") and not callable(v)}
    json.dump(dict(args=args, data=st.stats, common_version=COMMON_VERSION, **extra), open(paths["config"], "w"),
              indent=1, default=str)


def cumulative(rows, total_key):
    """sum of a per-step time over the evaluated steps (for the cumulative cost comparison)."""
    return float(sum(r.get(total_key) or 0.0 for r in rows))


def write_summary_csv(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "summary_*.json"))):
        s = json.load(open(path))
        row = {k: s[k] for k in ("run", "dataset", "seed", "steps", "minutes") if k in s}
        for block in ("after_warmup_mean", "cumulative"):
            for k, v in s.get(block, {}).items():
                row[f"{block}_{k}"] = v
        for k, v in s.get("final", {}).items():
            if isinstance(v, (int, float)) or v is None:
                row[f"final_{k}"] = v
        rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(results, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def summarise(rows, run, dataset, seed, minutes, t_warmup, mean_keys, cum_pairs, tuning):
    """means over the evaluated steps AFTER the warm-up, cumulative times (+ tuning), final step."""
    ev = [r for r in rows if r.get("evaluated") and r["t"] > t_warmup]
    mean = lambda k: (float(np.mean([r[k] for r in ev if r.get(k) is not None]))
                      if any(r.get(k) is not None for r in ev) else None)
    cum = {}
    allev = [r for r in rows if r.get("evaluated")]
    for name, key, add_tuning in cum_pairs:
        cum[name] = cumulative(allev, key) + (tuning.get("seconds", 0.0) if add_tuning and tuning else 0.0)
    return dict(run=run, dataset=dataset, seed=seed, steps=len(rows), evaluated_after_warmup=len(ev),
                t_warmup=t_warmup, minutes=round(minutes, 2), tuning={k: v for k, v in (tuning or {}).items()
                                                                     if k != "grid"},
                after_warmup_mean={k: mean(k) for k in mean_keys}, cumulative=cum, final=rows[-1])
