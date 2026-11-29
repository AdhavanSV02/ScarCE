#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline1_condensation.py - Baseline 1 (evolving graph condensation), part (i): GRAPH CONDENSATION
==================================================================================================
Aim (notes, 9 Nov 2026, page B1)
  * producing a condensed graph G~_t at each time step and training the GCN on it is far cheaper than
    training the GCN on the whole graph G_t at each time step;
  * the accuracy of the GCN trained on G~_t is comparable to that of the GCN trained on G_t.

To do (same page)
  * at each time step record the time taken to produce G~_t and train a GCN on it, and the time taken to
    train the same GCN on the original graph G_t;
  * record the accuracies of both GCNs on the unlabelled nodes that have arrived.

Dataset  ogbn-arxiv-real = ogbn-arxiv (OGB loader), papers arriving in order of publication year.
Setting  setting 1 of the 9: raw features, all training labels.  Condenser: GECC with warm start (G~_t evolves
         from G~_{t-1}), imported from stream_egc.py, so it is the same condenser as in the 9-setting runs.

Data and stream
  1  load ogbn-arxiv with the OGB loader: 128-d features, 40 classes, publication year, official split
     (train = papers up to 2017, valid = 2018, test = 2019 and later)
  2  make the citation edges undirected; remove self-loops and duplicate edges
  3  z-score every feature column (mean 0, std 1 over all papers; no labels are used)
  4  arrival: sort the papers by year (ascending); papers of the same year are ordered by a random number
     (seeded); the sorted list is cut into T = 100 equal blocks, block t = the papers arriving at step t.
     Every paper, so every training paper, has arrived by step T.
  5  an edge arrives at the step at which the later of its two papers arrives; G_t = the graph on all
     papers that have arrived by step t (with every edge among them)
  6  labels (setting 1): every TRAINING paper that has arrived is labelled; valid and test papers never are

Every time step t
  a  GECC builds G~_t from G_t (budget r * n_t, warm start from G~_{t-1})
  b  GCN trained only on G~_t (eval_runs runs with different seeds), then predicts on G_t
  c  the same GCN trained on G_t with the same labels, then predicts on G_t
  d  goodness measures and times of both are written to steps.jsonl

Goodness measures (for both GCNs, on two groups of nodes)
  "test"        the test papers that have arrived (official OGB test set; arrive only near the end)
  "unlab"       every arrived paper without a label = valid + test papers (notes: "all the unlabelled nodes
                arrived"). NB the valid papers are also used to pick the best training epoch.
  acc           accuracy
  micro_f1      micro-F1 (equals accuracy when every node has one label; kept because DyGC reports it)
  macro_f1      mean F1 over the classes present in the group
  fidelity      share of nodes where the G~ GCN predicts the same class as the G GCN (prediction agreement)
  kl            mean KL( p_G || p_G~ ) between the two softmax outputs ("soft" fidelity, 0 = identical)
  DyGC paper measures (Liu et al., "Dynamic Graph Condensation", arXiv 2506.13099):
    rel_micro_f1  100 * micro-F1(G~ GCN) / micro-F1(G GCN) on "test"  (DyGC Table 2 calls this "Fidelity")
    rel_macro_f1  the same for macro-F1
    storage_mb    size of G_t and G~_t (features + edges), and their ratio
    epochs_per_s  training speed of both GCNs, and the speed-up (DyGC Fig. 4)

Times (seconds, GPU synchronised before and after)
  aggregate     GECC feature pre-propagation on G_t (part of producing G~_t)
  cluster       GECC clustering (part of producing G~_t)
  condense      aggregate + cluster
  train         optimisation steps only (one GCN; mean over the eval_runs GCNs for G~)
  select        best-epoch checks on the valid papers (reported separately, not in the totals)
  predict       one forward pass on G_t + argmax
  cond_total    condense + train + predict      full_total = train + predict
  speedup       full_total / cond_total

Output   <results>/<run>/      run = ogbn-arxiv-real_gecc_raw_all_T<T>_s<seed>
  config.json        arguments and data statistics
  steps.jsonl        one JSON line per finished time step (all of the above)
  state.pt           checkpoint after every step (G~_t, random-number states) -> resume
  log_<run>.txt      the run log
  summary.json       final step + means over the steps;  DONE = the run has finished
  <results>/summary.csv   one row per run, rebuilt after every run

Resume   run the same command again: finished runs (DONE) are skipped, an unfinished run continues after its
         last finished step. A run folder made with different arguments is never mixed: the script stops.

Usage
  python baseline1_condensation.py                                   # seed 1, T = 100, data in ./data
  python baseline1_condensation.py --seeds 1,2,3 --data /content/drive/MyDrive/DScMinorScripts/egc/data
  python baseline1_condensation.py --list                            # status of the runs only
Needs stream_egc.py in the same folder.
"""

import argparse
import csv
import glob
import json
import logging
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from stream_egc import (PRESETS, CondensedGraph, CondenseContext, GCN, GECCCondenser,  # noqa: E402
                        GraphView, gecc_aggregate)

SCRIPT_VERSION = "2026-11-14a"
DATASET = "ogbn-arxiv-real"


# =============================================================================
# 1. ARGUMENTS
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(HERE, "data"), help="where the OGB data is (downloaded once)")
    p.add_argument("--results", default=os.path.join(HERE, "results_baselines", "bl1_condensation"))
    p.add_argument("--seeds", default="1", help="comma list, e.g. 1,2,3 (one run per seed)")
    p.add_argument("--T", type=int, default=100, help="number of time steps")
    p.add_argument("--reduction_rate", type=float, default=PRESETS["ogbn-arxiv-real"][5],
                   help="budget of G~_t = reduction_rate * (papers arrived)  (GECC preset for arxiv: 0.01)")
    p.add_argument("--warm_start", action=argparse.BooleanOptionalAction, default=True,
                   help="G~_t starts from G~_{t-1} (evolving condensed graph)")
    p.add_argument("--epochs", type=int, default=300, help="training epochs of every GCN")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--eval_runs", type=int, default=3, help="GCNs trained on G~_t per step (different seeds)")
    p.add_argument("--eval_every", type=int, default=1,
                   help="train and evaluate the GCNs every k steps (G~_t is still built at every step)")
    p.add_argument("--gpu", type=int, default=0, help="-1 = CPU")
    p.add_argument("--list", action="store_true", help="only print the status of every run")
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    return a


# settings of GECC, identical to the defaults of stream_egc.py (so the condenser is the 9-setting one)
ALPHA, BETA, GAMMA, FUZZINESS, DEPTH, _ = PRESETS["ogbn-arxiv-real"]
GECC_ARGS = SimpleNamespace(soft_membership=True, min_soft=0.25, conf_pow=1.0, w_lab=3.0, loss_kappa=0.0,
                            min_per_class=1, restarts=3, kmeans_iters=20, balance_alpha=0.1, fuzziness=FUZZINESS)

# the arguments that must match when an unfinished run is resumed
RESUME_KEYS = ["T", "reduction_rate", "warm_start", "epochs", "hidden", "lr", "wd", "eval_runs", "eval_every"]


def run_name(a, seed):
    tag = "" if a.warm_start else "_scratch"
    return f"{DATASET}_gecc_raw_all{tag}_T{a.T}_s{seed}"


# =============================================================================
# 2. DATA: ogbn-arxiv with the OGB loader
# =============================================================================
def load_ogbn_arxiv(data_root):
    """features, labels, year and the official split of ogbn-arxiv (downloaded by OGB the first time)."""
    from ogb.nodeproppred import PygNodePropPredDataset
    original_load = torch.load                       # PyTorch >= 2.6 refuses OGB's files without this
    torch.load = lambda *args, **kw: original_load(*args, **{**kw, "weights_only": False})
    try:
        dataset = PygNodePropPredDataset("ogbn-arxiv", root=data_root)
    finally:
        torch.load = original_load
    data, split = dataset[0], dataset.get_idx_split()
    return dict(x=data.x.numpy().astype(np.float32),
                y=data.y.view(-1).numpy().astype(np.int64),
                edge_index=data.edge_index.numpy().astype(np.int64),
                year=data.node_year.view(-1).numpy().astype(np.int64),
                train=split["train"].numpy(), valid=split["valid"].numpy(), test=split["test"].numpy())


# =============================================================================
# 3. STREAM: arrival order, edges, time steps
# =============================================================================
@dataclass
class Stream:
    N: int                    # papers
    C: int                    # classes
    T: int                    # time steps
    x: torch.Tensor           # [N, 128] z-scored features, rows in ARRIVAL order
    y: torch.Tensor           # [N] labels, arrival order
    year: np.ndarray          # [N] publication year, arrival order
    is_train: np.ndarray      # [N] bool, official split, arrival order
    is_valid: np.ndarray
    is_test: np.ndarray
    step: np.ndarray          # [N] arrival step 1..T (ascending, because rows are in arrival order)
    n_t: np.ndarray           # n_t[t] = papers arrived by step t  (n_t[0] = 0)  -> G_t has nodes 0 .. n_t[t]-1
    m_t: np.ndarray           # m_t[t] = edges among them          -> G_t has edges 0 .. m_t[t]-1
    e_lo: torch.Tensor        # [M] earlier paper of every undirected edge
    e_hi: torch.Tensor        # [M] later paper; edges sorted by e_hi, so the edges of G_t are a prefix
    stats: dict


def build_stream(raw, T, seed, log):
    x, y, year = raw["x"], raw["y"], raw["year"]
    N, C = len(y), int(y.max()) + 1
    stats = dict(papers=N, classes=C, directed_edges_in_file=int(raw["edge_index"].shape[1]))

    # --- 1. undirected edges without self-loops and duplicates -------------------------------------------
    src, dst = raw["edge_index"]
    self_loop = src == dst
    lo, hi = np.minimum(src, dst)[~self_loop], np.maximum(src, dst)[~self_loop]
    key = np.unique(lo * N + hi)                       # one key per undirected pair -> duplicates disappear
    lo, hi = key // N, key % N
    stats.update(self_loops_removed=int(self_loop.sum()),
                 duplicates_removed=int((~self_loop).sum() - len(key)),
                 undirected_edges=int(len(key)))

    # --- 2. z-score every feature column (over all papers, label-free) -----------------------------------
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)

    # --- 3. arrival: by year, random order inside a year, T equal blocks ---------------------------------
    rng = np.random.RandomState(seed)
    tie_break = rng.rand(N)                            # one random number per paper (seeded)
    order = np.lexsort((tie_break, year))              # sort by year first, then by the random number
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)                         # rank[i] = position of paper i in the sorted list
    step_of_paper = rank * T // N + 1                  # cut the sorted list into T equal blocks -> step 1..T

    # --- 4. renumber the papers in arrival order (new id = rank) -----------------------------------------
    new_id = rank
    is_train, is_valid, is_test = (np.zeros(N, bool) for _ in range(3))
    is_train[new_id[raw["train"]]] = True
    is_valid[new_id[raw["valid"]]] = True
    is_test[new_id[raw["test"]]] = True
    x, y, year, step = x[order], y[order], year[order], step_of_paper[order]

    # --- 5. edge arrival: an edge appears when its LATER paper arrives -----------------------------------
    a, b = new_id[lo], new_id[hi]
    e_lo, e_hi = np.minimum(a, b), np.maximum(a, b)
    by_later = np.argsort(e_hi, kind="stable")
    e_lo, e_hi = e_lo[by_later], e_hi[by_later]
    n_t = np.searchsorted(step, np.arange(T + 1), side="right")    # papers with step <= t
    m_t = np.searchsorted(e_hi, n_t, side="left")                  # edges whose later paper id < n_t

    stats.update(train=int(is_train.sum()), valid=int(is_valid.sum()), test=int(is_test.sum()),
                 year_min=int(year.min()), year_max=int(year.max()),
                 papers_per_step=int(N // T),
                 last_step_with_new_train=int(step[is_train].max()),
                 first_step_with_valid=int(step[is_valid].min()),
                 first_step_with_test=int(step[is_test].min()))
    log.info(f"[data] {N:,} papers, {C} classes, {stats['undirected_edges']:,} undirected edges "
             f"({stats['self_loops_removed']} self-loops, {stats['duplicates_removed']:,} duplicates removed), "
             f"years {stats['year_min']}-{stats['year_max']}")
    log.info(f"[data] split train/valid/test = {stats['train']:,}/{stats['valid']:,}/{stats['test']:,}; "
             f"T={T}, ~{stats['papers_per_step']:,} papers per step; new training papers until step "
             f"{stats['last_step_with_new_train']}, valid from step {stats['first_step_with_valid']}, "
             f"test from step {stats['first_step_with_test']}")
    return Stream(N, C, T, torch.from_numpy(x), torch.from_numpy(y), year, is_train, is_valid, is_test, step,
                  n_t, m_t, torch.from_numpy(e_lo), torch.from_numpy(e_hi), stats)


# =============================================================================
# 4. GOODNESS MEASURES
# =============================================================================
def classification_scores(pred, true, C):
    """accuracy, micro-F1 and macro-F1 (macro over the classes present in `true`)."""
    if true.numel() == 0:
        return dict(acc=None, micro_f1=None, macro_f1=None)
    tp = torch.bincount(true[pred == true], minlength=C).float()
    n_pred = torch.bincount(pred, minlength=C).float()
    n_true = torch.bincount(true, minlength=C).float()
    fp, fn = n_pred - tp, n_true - tp
    micro = (2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())).item()
    f1_per_class = 2 * tp / (n_pred + n_true).clamp_min(1e-12)
    present = n_true > 0
    return dict(acc=(pred == true).float().mean().item(), micro_f1=micro,
                macro_f1=f1_per_class[present].mean().item())


def fidelity_scores(prob_cond, prob_full):
    """agreement of the predicted classes, and mean KL(p_full || p_cond)."""
    if prob_cond.shape[0] == 0:
        return dict(fidelity=None, kl=None)
    agree = (prob_cond.argmax(1) == prob_full.argmax(1)).float().mean().item()
    p, q = prob_full.clamp_min(1e-8), prob_cond.clamp_min(1e-8)
    kl = (p * (p.log() - q.log())).sum(1).mean().item()
    return dict(fidelity=agree, kl=kl)


def mean_std(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None, None
    return float(np.mean(vals)), float(np.std(vals))


def megabytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors) / 2 ** 20


# =============================================================================
# 5. TRAINING AND PREDICTION WITH TIMERS
# =============================================================================
def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def synced_clock(device):
    """time.perf_counter() after waiting for the GPU, so GPU work is counted where it happens."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def train_gcn_timed(model, x, adj, y, idx, a, device, select=None):
    """Adam + cross-entropy for a.epochs epochs. If `select` is given, the epoch with the best validation
    accuracy is kept. Returns the optimisation time and the selection time separately."""
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    train_sec = select_sec = 0.0
    best_score, best_state = -1.0, None
    for _ in range(a.epochs):
        t0 = synced_clock(device)
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        if idx is not None:
            out = out[idx]
        F.cross_entropy(out, y).backward()
        opt.step()
        t1 = synced_clock(device)
        train_sec += t1 - t0
        if select is not None:
            model.eval()
            with torch.no_grad():
                score = select(model)
            if score > best_score:
                best_score, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
            select_sec += synced_clock(device) - t1
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(train_sec=train_sec, select_sec=select_sec, best_valid_acc=best_score if select else None)


@torch.no_grad()
def predict_timed(model, H, A_hat, device):
    t0 = synced_clock(device)
    prob = F.softmax(model(H, A_hat), 1)
    pred = prob.argmax(1)
    return prob, pred, synced_clock(device) - t0


def validation_selector(H, A_hat, y, valid_idx):
    if valid_idx.numel() == 0:
        return None                                   # no valid paper yet -> keep the last epoch
    return lambda model: (model(H, A_hat)[valid_idx].argmax(1) == y[valid_idx]).float().mean().item()


# =============================================================================
# 6. ONE TIME STEP
# =============================================================================
def condense_step(st, t, gv, H, labeled, cond_prev, a, device):
    """GECC on G_t (setting 1: only the revealed labels, no pseudo-labels). Returns G~_t and its times."""
    n_t = gv.n
    t0 = synced_clock(device)
    agg = gecc_aggregate(gv.A_hat, H, ALPHA, BETA, GAMMA, DEPTH)          # GECC pre-propagation on G_t
    t1 = synced_clock(device)
    lab_idx = labeled[:n_t].nonzero().squeeze(1)
    P = torch.full((n_t, st.C), 1.0 / st.C, device=device)                 # unlabelled: uniform, never used
    P[lab_idx] = F.one_hot(st.y_dev[lab_idx], st.C).float()               # labelled: one-hot
    budget = max(int(a.reduction_rate * n_t), st.C * GECC_ARGS.min_per_class)
    ctx = CondenseContext(agg=agg, P=P, lab_mask=labeled[:n_t], tau=2.0, budget=budget,
                          prev=cond_prev if a.warm_start else None,
                          cls_loss=torch.full((st.C,), float("nan"), device=device), extra_restarts=0, C=st.C,
                          H=H, t=t, gv=gv, elig=torch.ones(n_t, dtype=torch.bool, device=device))
    cg = GECCCondenser(GECC_ARGS, device).condense(ctx)
    t2 = synced_clock(device)
    return cg, budget, dict(aggregate=t1 - t0, cluster=t2 - t1, condense=t2 - t0)


def evaluate_step(st, gv, H, labeled, cg, seed, a, device):
    """GCN on G~_t (eval_runs seeds) and GCN on G_t, both predict on G_t. Returns flat measures + times."""
    n_t, y = gv.n, st.y_dev[:gv.n]
    arrived = torch.arange(n_t, device=device)
    groups = {"test": arrived[st.is_test_dev[:n_t]],
              "unlab": arrived[~labeled[:n_t]]}                          # valid + test papers that arrived
    valid_idx = arrived[st.is_valid_dev[:n_t]]
    select = validation_selector(H, gv.A_hat, y, valid_idx)
    lab_idx = labeled[:n_t].nonzero().squeeze(1)
    rec = {}

    # --- GCN on the full graph G_t (same labels) -----------------------------------------------------------
    seed_everything(seed + 200)
    full = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
    tf = train_gcn_timed(full, H, gv.A_hat, y[lab_idx], lab_idx, a, device, select)
    prob_full, pred_full, pf = predict_timed(full, H, gv.A_hat, device)
    for g, idx in groups.items():
        for k, v in classification_scores(pred_full[idx], y[idx], st.C).items():
            rec[f"full_{g}_{k}"] = v
    rec.update(time_full_train=tf["train_sec"], time_full_select=tf["select_sec"], time_full_predict=pf,
               time_full_total=tf["train_sec"] + pf, full_epochs_per_s=a.epochs / max(tf["train_sec"], 1e-9))

    # --- GCN on the condensed graph G~_t (identity adjacency, as in GECC), eval_runs seeds -----------------
    runs = []
    for r in range(a.eval_runs):
        seed_everything(seed + 100 + r)
        model = GCN(H.shape[1], a.hidden, st.C).to(device)
        tc = train_gcn_timed(model, cg.feat, cg.adj, cg.labels, None, a, device, select)
        prob_c, pred_c, pc = predict_timed(model, H, gv.A_hat, device)
        one = dict(train=tc["train_sec"], select=tc["select_sec"], predict=pc)
        for g, idx in groups.items():
            one.update({f"{g}_{k}": v for k, v in classification_scores(pred_c[idx], y[idx], st.C).items()})
            one.update({f"{g}_{k}": v for k, v in fidelity_scores(prob_c[idx], prob_full[idx]).items()})
        runs.append(one)
    for k in runs[0]:
        mu, sd = mean_std([run[k] for run in runs])
        if k in ("train", "select", "predict"):
            rec[f"time_cond_{k}"] = mu
        elif k.endswith(("_fidelity", "_kl")):
            rec[k.replace("test_", "fid_test_").replace("unlab_", "fid_unlab_")] = mu
        else:
            rec[f"cond_{k}"], rec[f"cond_{k}_std"] = mu, sd
    rec["cond_epochs_per_s"] = a.epochs / max(rec["time_cond_train"], 1e-9)

    # --- DyGC paper measures --------------------------------------------------------------------------------
    for m in ("micro_f1", "macro_f1"):
        c, f = rec.get(f"cond_test_{m}"), rec.get(f"full_test_{m}")
        rec[f"dygc_rel_{m}"] = 100 * c / f if (c is not None and f) else None
    rec["dygc_train_speedup"] = rec["cond_epochs_per_s"] / rec["full_epochs_per_s"]
    rec.update(n_test=int(groups["test"].numel()), n_unlab=int(groups["unlab"].numel()),
               n_valid=int(valid_idx.numel()), full_best_valid_acc=tf["best_valid_acc"])
    return rec


# =============================================================================
# 7. CHECKPOINT, LOG, SUMMARY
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


def save_checkpoint(path, t, cg):
    state = dict(t=t, script_version=SCRIPT_VERSION,
                 cond=dict(feat=cg.feat.cpu(), labels=cg.labels.cpu(), mass=cg.mass.cpu()),
                 rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)                              # never leaves a half-written checkpoint behind


def load_checkpoint(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(state["rng"]["python"])
    np.random.set_state(state["rng"]["numpy"])
    torch.set_rng_state(state["rng"]["torch"])
    if state["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    c = state["cond"]
    cg = CondensedGraph(c["feat"].to(device), c["labels"].to(device), c["mass"].to(device))
    return state["t"], cg


def read_steps(path, last_t=None):
    """finished steps from steps.jsonl; with last_t, lines after the checkpoint are dropped (and the file
    rewritten), so a step that was logged but not checkpointed is simply run again."""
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


def summarise(rows, run, seed, minutes):
    """final step + means over the steps (times) and over the steps with test papers (measures)."""
    final = rows[-1]
    timed = [r for r in rows if "time_full_total" in r]
    with_test = [r for r in timed if r.get("n_test", 0) > 0]
    mean = lambda rs, k: float(np.mean([r[k] for r in rs if r.get(k) is not None])) if any(
        r.get(k) is not None for r in rs) else None
    time_keys = [k for k in final if k.startswith("time_")] + ["speedup"]
    measure_keys = [k for k in timed[-1] if k.startswith(("cond_test", "full_test", "fid_test", "dygc_"))
                    and not k.endswith("_std")] if timed else []
    return dict(run=run, dataset=DATASET, condenser="gecc", setting="raw_all", seed=seed, steps=len(rows),
                minutes=round(minutes, 2), script_version=SCRIPT_VERSION,
                final={k: final[k] for k in final},
                mean_over_steps={k: mean(timed, k) for k in time_keys},
                mean_over_steps_with_test={k: mean(with_test, k) for k in measure_keys},
                steps_with_test=[r["t"] for r in with_test])


def write_summary_csv(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "summary.json"))):
        s = json.load(open(path))
        row = dict(run=s["run"], seed=s["seed"], steps=s["steps"], minutes=s["minutes"])
        f = s["final"]
        for k in ("n", "budget", "n_syn", "n_test", "cond_test_acc", "cond_test_acc_std", "cond_test_macro_f1",
                  "full_test_acc", "full_test_macro_f1", "fid_test_fidelity", "fid_test_kl",
                  "cond_unlab_acc", "full_unlab_acc", "fid_unlab_fidelity", "dygc_rel_micro_f1",
                  "dygc_rel_macro_f1", "storage_full_mb", "storage_cond_mb", "dygc_train_speedup",
                  "time_condense", "time_cond_total", "time_full_total", "speedup"):
            row[f"final_{k}"] = f.get(k)
        for k, v in s["mean_over_steps"].items():
            row[f"mean_{k}"] = v
        rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(results, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def status(results, name):
    d = os.path.join(results, name)
    if os.path.exists(os.path.join(d, "DONE")):
        return "DONE"
    if os.path.exists(os.path.join(d, "state.pt")):
        return f"partial (step {len(read_steps(os.path.join(d, 'steps.jsonl')))} done)"
    return "todo"


# =============================================================================
# 8. ONE RUN (one seed)
# =============================================================================
def run(a, seed, raw):
    name = run_name(a, seed)
    out = os.path.join(a.results, name)
    os.makedirs(out, exist_ok=True)
    log = make_logger(os.path.join(out, f"log_{name}.txt"))
    device = torch.device(a.device)
    paths = {k: os.path.join(out, f) for k, f in
             dict(config="config.json", steps="steps.jsonl", state="state.pt", summary="summary.json",
                  done="DONE").items()}

    # --- refuse to mix a run folder with different arguments ----------------------------------------------
    if os.path.exists(paths["config"]):
        old = json.load(open(paths["config"]))["args"]
        diff = {k: (old.get(k), getattr(a, k)) for k in RESUME_KEYS if old.get(k) != getattr(a, k)}
        if diff:
            log.info(f"[stop] {name} was started with other arguments {diff}; use another --results folder")
            sys.exit(2)

    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}")
    seed_everything(seed)
    st = build_stream(raw, a.T, seed, log)
    st.y_dev = st.y.to(device)
    st.is_test_dev = torch.from_numpy(st.is_test).to(device)
    st.is_valid_dev = torch.from_numpy(st.is_valid).to(device)
    x_dev, e_lo, e_hi = st.x.to(device), st.e_lo.to(device), st.e_hi.to(device)
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "seeds"}, seed=seed, data=st.stats,
                   gecc=dict(alpha=ALPHA, beta=BETA, gamma=GAMMA, depth=DEPTH, **vars(GECC_ARGS)),
                   script_version=SCRIPT_VERSION), open(paths["config"], "w"), indent=1)

    # --- resume after the last checkpointed step ----------------------------------------------------------
    start, cond_prev = 1, None
    if os.path.exists(paths["state"]):
        last_t, cond_prev = load_checkpoint(paths["state"], device)
        done_rows = read_steps(paths["steps"], last_t)
        start = last_t + 1
        log.info(f"[resume] {len(done_rows)} steps already done -> continuing at step {start}")
    else:
        read_steps(paths["steps"], 0)                  # an old steps.jsonl without checkpoint is cleared

    t_run = time.time()
    labeled = torch.zeros(st.N, dtype=torch.bool, device=device)
    labeled[torch.from_numpy(st.is_train & (st.step < start)).to(device)] = True   # labels revealed before
    for t in range(start, a.T + 1):
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        gv = GraphView(e_lo[:m_t], e_hi[:m_t], n_t)                       # G_t (edges = a prefix)
        H = x_dev[:n_t]
        new_train = torch.arange(n_prev, n_t, device=device)[torch.from_numpy(st.is_train[n_prev:n_t]).to(device)]
        labeled[new_train] = True                                          # setting 1: every arrived train paper

        cg, budget, tcond = condense_step(st, t, gv, H, labeled, cond_prev, a, device)
        rec = dict(t=t, n=n_t, m=m_t, new_papers=n_t - n_prev,
                   years=[int(st.year[n_prev]), int(st.year[n_t - 1])],
                   n_lab=int(labeled[:n_t].sum()), budget=budget, n_syn=int(cg.feat.shape[0]),
                   time_aggregate=tcond["aggregate"], time_cluster=tcond["cluster"],
                   time_condense=tcond["condense"],
                   storage_full_mb=megabytes(H, gv.lo, gv.hi), storage_cond_mb=megabytes(cg.feat, cg.labels))
        rec["storage_ratio"] = rec["storage_cond_mb"] / rec["storage_full_mb"]

        if t % a.eval_every == 0 or t == a.T:
            rec.update(evaluate_step(st, gv, H, labeled, cg, seed, a, device))
            rec["time_cond_total"] = rec["time_condense"] + rec["time_cond_train"] + rec["time_cond_predict"]
            rec["speedup"] = rec["time_full_total"] / max(rec["time_cond_total"], 1e-9)
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:                              # 1) the step's results
            fh.write(json.dumps(rec) + "\n")
        save_checkpoint(paths["state"], t, cg)                             # 2) then the checkpoint
        cond_prev = cg
        log.info(step_line(rec))

    rows = read_steps(paths["steps"])
    json.dump(summarise(rows, name, seed, (time.time() - t_run) / 60), open(paths["summary"], "w"), indent=1)
    open(paths["done"], "w").close()
    write_summary_csv(a.results)
    log.info(f"[done] {name} -> {paths['summary']}")


def step_line(r):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = (f"[t={r['t']:03d}] n={r['n']:,} lab={r['n_lab']:,} G~={r['n_syn']}/{r['budget']} "
         f"condense {r['time_condense']:.2f}s")
    if "time_full_total" in r:
        s += (f" | G~ GCN train {r['time_cond_train']:.2f}s pred {r['time_cond_predict']:.3f}s"
              f" | G GCN train {r['time_full_train']:.2f}s pred {r['time_full_predict']:.3f}s"
              f" | speed-up {r['speedup']:.1f}x"
              f" | test({r['n_test']:,}) acc G~ {pc(r['cond_test_acc'])} G {pc(r['full_test_acc'])}"
              f" | unlab({r['n_unlab']:,}) acc G~ {pc(r['cond_unlab_acc'])} G {pc(r['full_unlab_acc'])}"
              f" fid {pc(r['fid_unlab_fidelity'])}")
    return s


# =============================================================================
# 9. MAIN: all seeds, skipping finished runs
# =============================================================================
def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    names = [run_name(a, s) for s in a.seeds]
    if a.list:
        for n in names:
            print(f"  {n:50s} {status(a.results, n)}")
        return
    todo = [s for s, n in zip(a.seeds, names) if status(a.results, n) != "DONE"]
    for s, n in zip(a.seeds, names):
        if s not in todo:
            print(f"[skip] {n} (DONE)")
    if not todo:
        write_summary_csv(a.results)
        return
    print(f"[data] loading ogbn-arxiv from {a.data} (OGB downloads it the first time) ...", flush=True)
    raw = load_ogbn_arxiv(a.data)
    for s in todo:
        run(a, s, raw)


if __name__ == "__main__":
    main()
