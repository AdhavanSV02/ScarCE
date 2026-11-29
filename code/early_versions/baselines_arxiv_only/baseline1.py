#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline1.py - Baseline 1: EVOLVING GRAPH CONDENSATION on ogbn-arxiv-real (scarce labels, raw features)
======================================================================================================
Upgraded version of egc/baseline1_condensation.py (which is left unchanged). One pass over the stream measures
both sub-parts of baseline 1 of the notes (9 Nov 2026, pages B1-B2), on the same graph and labels at every step.

Part (i)  Graph condensation
  Aim    producing G~_t at each step and training the GCN on it is far cheaper than training the GCN on the whole
         graph G_t, and its accuracy is comparable.
  Models FULL   GCN trained on G_t at every step (the reference)
         EVO    GCN trained on the evolving condensed graph G~_t (GECC, warm start from G~_{t-1})

Part (ii) Evolving condensed graph
  Aim    evolving the condensed graph is needed, and it is still cheaper than training on the whole graph.
         Question: if training at every step is expensive, why not train once on the first graph and keep predicting?
  1) frozen models, trained ONCE at the freeze step (default t = 1, the first graph) and never retrained:
         FROZEN_FULL   GCN trained on G_1, then only predicts on G_t at every later step
         FROZEN_COND   GCN trained on G~_1, then only predicts on G_t
     compared with EVO, which is retrained on the evolved G~_t at every step
  2) rebuild vs evolve:
         SCRATCH   GCN trained on a condensed graph built from scratch at every step (no warm start)
     time to build G~_t from scratch vs evolving G~_{t-1}, and the accuracies of both

Setting  scarce labels (k = 1 label per class per step, setting 4 of the 9), raw features, no pseudo-labels.
         Labels are revealed only from the TRAINING papers: newly arrived ones first; when a class has no new
         training paper, an older unlabelled one is revealed instead (top-up, as in stream_egc.reveal).

Evaluation (the main change from baseline1_condensation.py)
  At every step every model predicts ALL UNLABELLED PAPERS THAT HAVE ARRIVED (the papers whose label was not
  revealed). Their true labels are used ONLY to score the predictions: they never enter a training loss or the
  condensation.
  Best epoch (default --select valid): every GCN trains for --epochs epochs; every --select_every epochs its
  accuracy on the ARRIVED VALIDATION papers (2018) is checked and the weights of the best epoch are kept. Before
  the first validation paper arrives (step ~54) there is nothing to check and the last epoch is kept.
  Because the validation labels choose the epoch, the validation papers are left out of the main group and get
  their own group. (--select none: fixed epochs, no label is looked at, and "unlab" includes the validation papers.)
  Groups of nodes (every measure is reported for each):
    unlab        all arrived unlabelled papers whose labels the models never use      <- MAIN number
                 (= unrevealed training papers + arrived test papers; + validation papers with --select none)
    unlab_train  arrived training papers whose label is not revealed
    valid        arrived validation papers (used to choose the best epoch with --select valid)
    test         arrived test papers (per_year: 30 % of every year; ogb: the papers from 2019 on)

Data and stream (as in baseline1_condensation.py)
  ogbn-arxiv from the OGB loader; undirected edges without self-loops and duplicates; z-scored features (over all
  papers, label-free); papers sorted by year, random order inside a year (seeded), cut into T = 100 equal blocks
  (all papers have arrived by step T); an edge arrives when its later paper arrives; G_t = graph on the arrived
  papers.
Split (--split, default per_year)
  per_year  every publication year is split on its own: inside each (year, class) group the papers are shuffled
            (seeded) and 60 % become training, 10 % validation, 30 % test papers (rounded; very small groups round
            towards training). So every step brings training, validation and test papers, best-epoch selection
            works from step 1, and drift over time is kept (papers still arrive in year order).
  ogb       the official OGB split: train <= 2017, valid = 2018, test >= 2019 (validation papers arrive only from
            step ~54, test papers from step ~72; comparable with the OGB leaderboard).
  The split has its own seeded random generator, so it is identical for every setting and model of a seed.

Goodness measures (per model and group)
  acc, micro_f1 (= acc for single-label data; reported because DyGC reports it), macro_f1
  fid   fidelity = share of nodes where the model predicts the same class as FULL (the GCN retrained on G_t)
  kl    mean KL(p_FULL || p_model), a soft fidelity (0 = identical predicted probabilities)
  DyGC paper measures (arXiv 2506.13099): rel_micro_f1 / rel_macro_f1 = 100 * score(model) / score(FULL)
        ("Fidelity" in DyGC's Table 2); storage of G_t and G~_t (MB); training speed (epochs/s) and speed-up

Times (seconds; the GPU is synchronised before and after each timed part)
  condense  feature aggregation on G_t + GECC clustering (EVO: warm start, SCRATCH: from scratch)
  train     optimisation steps of one GCN (mean over the eval_runs GCNs for the condensed graphs)
  select    best-epoch checks on the validation papers (reported separately, never part of the totals)
  predict   one forward pass on G_t + argmax
  total     EVO / SCRATCH: condense + train + predict;  FULL: train + predict;  FROZEN: predict (+ their one-off
            training time at the freeze step, stored as freeze_* in the step record of that step)
  speedup   FULL total / EVO total  (and / SCRATCH total)

Output   <results>/<run>/     run = e.g. ogbn-arxiv-real_gecc_raw_scarce_k1_peryear_sel-valid_T100_s1
  config_<run>.json     arguments, data statistics, GECC settings
  steps_<run>.jsonl     one JSON line per finished step: every measure and time above
  state_<run>.pt        checkpoint after every step (G~_t, revealed labels, frozen models, random states)
  log_<run>.txt         the run log
  summary_<run>.json    final step + means
  DONE                  the run has finished
  <results>/summary.csv   one row per run
Resume   run the same command again: finished runs are skipped, an unfinished run continues after its last
         finished step with exactly the same labels and frozen models. A run folder made with different
         arguments is never mixed (the script stops).

Usage
  python baseline1.py                                    # seed 1; data in ../egc/data; results in ./results/baseline1
  python baseline1.py --seeds 1,2,3 --data /content/data
  python baseline1.py --freeze_step 10                   # freeze after 10 steps instead of the first graph
  python baseline1.py --split ogb                        # official OGB split (check run, comparable with OGB)
  python baseline1.py --list                             # status of the runs only
Needs stream_egc.py, found next to this file or in ../egc (the GECC condenser is imported from it, so it is the
same condenser as in the 9-setting runs).
"""

import argparse
import copy
import csv
import glob
import json
import logging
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
EGC_DIRS = [HERE, os.path.join(os.path.dirname(HERE), "egc"), os.environ.get("EGC_DIR", "")]
EGC_DIR = next((d for d in EGC_DIRS if d and os.path.exists(os.path.join(d, "stream_egc.py"))), None)
if EGC_DIR is None:
    sys.exit("stream_egc.py not found: put it next to baseline1.py or in ../egc (or set EGC_DIR)")
sys.path.insert(0, EGC_DIR)
from stream_egc import (PRESETS, CondensedGraph, CondenseContext, GCN, GECCCondenser,  # noqa: E402
                        GraphView, gecc_aggregate)

SCRIPT_VERSION = "2026-11-15d"
DATASET = "ogbn-arxiv-real"
MODELS = ["full", "evo", "scratch", "frozen_full", "frozen_cond"]            # names used in steps_<run>.jsonl
SHORT = dict(full="G", evo="G~evo", scratch="G~scr", frozen_full="frozG", frozen_cond="frozG~")
GROUPS = ["unlab", "unlab_train", "valid", "test"]


# =============================================================================
# 1. ARGUMENTS
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = os.path.join(os.path.dirname(HERE), "egc", "data")
    p.add_argument("--data", default=default_data if os.path.isdir(default_data) else os.path.join(HERE, "data"),
                   help="where the OGB data is (downloaded there the first time)")
    p.add_argument("--results", default=os.path.join(HERE, "results", "baseline1"))
    p.add_argument("--seeds", default="1", help="comma list, e.g. 1,2,3 (one run per seed)")
    p.add_argument("--T", type=int, default=100, help="number of time steps")
    p.add_argument("--k_labels", type=int, default=1, help="labels revealed per class per step")
    p.add_argument("--topup", action=argparse.BooleanOptionalAction, default=True,
                   help="if a class has no new training paper, reveal an older unlabelled one")
    p.add_argument("--reduction_rate", type=float, default=PRESETS["ogbn-arxiv-real"][5],
                   help="budget of G~_t = reduction_rate * (papers arrived)  (GECC preset for arxiv: 0.01)")
    p.add_argument("--freeze_step", type=int, default=1,
                   help="step at which the FROZEN models are trained once (1 = the first graph, 't = 0' in the notes)")
    p.add_argument("--split", choices=["per_year", "ogb"], default="per_year",
                   help="per_year: 60/10/30 inside every (year, class) group; ogb: official split by year")
    p.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=True,
                   help="also build G~_t from scratch at every step (part ii-2)")
    p.add_argument("--select", choices=["valid", "none"], default="valid",
                   help="valid: keep the epoch with the best accuracy on the arrived validation papers (they are then "
                        "left out of the main group); none: train for exactly --epochs epochs, keep the last one")
    p.add_argument("--select_every", type=int, default=1,
                   help="check the validation accuracy every k epochs (each check = one forward pass on G_t; "
                        "k = 5 or 10 makes the runs faster)")
    p.add_argument("--epochs", type=int, default=300, help="training epochs of every GCN")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--eval_runs", type=int, default=3, help="GCNs trained on each condensed graph (different seeds)")
    p.add_argument("--eval_every", type=int, default=1,
                   help="train and evaluate the GCNs every k steps (G~_t is still built at every step)")
    p.add_argument("--gpu", type=int, default=0, help="-1 = CPU")
    p.add_argument("--list", action="store_true", help="only print the status of every run")
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    return a


# GECC settings, identical to the defaults of stream_egc.py (so the condenser is the one of the 9-setting runs)
ALPHA, BETA, GAMMA, FUZZINESS, DEPTH, _ = PRESETS["ogbn-arxiv-real"]
GECC_ARGS = SimpleNamespace(soft_membership=True, min_soft=0.25, conf_pow=1.0, w_lab=3.0, loss_kappa=0.0,
                            min_per_class=1, restarts=3, kmeans_iters=20, balance_alpha=0.1, fuzziness=FUZZINESS)

# arguments that must be identical when an unfinished run is resumed
RESUME_KEYS = ["split", "T", "k_labels", "topup", "reduction_rate", "freeze_step", "scratch", "select", "select_every", "epochs", "hidden",
               "lr", "wd", "eval_runs", "eval_every"]


# value of an argument in a config.json written by an older version that did not have it yet
OLD_DEFAULTS = dict(split="ogb", select_every=1)


def run_name(a, seed):
    tags = "_peryear" if a.split == "per_year" else ""                     # ogb split: no tag (older runs)
    tags += "" if a.select == "none" else f"_sel-{a.select}" + ("" if a.select_every == 1 else str(a.select_every))
    tags += "" if a.freeze_step == 1 else f"_freeze{a.freeze_step}"
    return f"{DATASET}_gecc_raw_scarce_k{a.k_labels}{tags}_T{a.T}_s{seed}"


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
# 3. STREAM: arrival order, edges, time steps  (identical to baseline1_condensation.py)
# =============================================================================
@dataclass
class Stream:
    N: int                    # papers
    C: int                    # classes
    T: int                    # time steps
    x: torch.Tensor           # [N, 128] z-scored features, rows in ARRIVAL order
    y: np.ndarray             # [N] labels, arrival order
    year: np.ndarray          # [N] publication year, arrival order
    is_train: np.ndarray      # [N] bool, training split (per_year or ogb), arrival order
    is_valid: np.ndarray
    is_test: np.ndarray
    step: np.ndarray          # [N] arrival step 1..T (ascending)
    n_t: np.ndarray           # n_t[t] = papers arrived by step t -> G_t has nodes 0 .. n_t[t]-1
    m_t: np.ndarray           # m_t[t] = edges among them         -> G_t has edges 0 .. m_t[t]-1
    e_lo: torch.Tensor        # [M] earlier paper of every undirected edge
    e_hi: torch.Tensor        # [M] later paper; edges sorted by e_hi, so the edges of G_t are a prefix
    stats: dict


def split_per_year(y, year, seed, fractions=(0.6, 0.1, 0.3)):
    """60 / 10 / 30 inside every (year, class) group. Returns three index arrays (original paper ids)."""
    rng = np.random.RandomState(seed + 7)               # its own generator: the split never changes the arrival
    train, valid, test = [], [], []
    for yr in np.unique(year):
        for c in np.unique(y[year == yr]):
            group = np.nonzero((year == yr) & (y == c))[0]
            rng.shuffle(group)
            n = len(group)
            n_train = int(np.floor(fractions[0] * n + 0.5))                  # rounded (0.5 -> up)
            n_valid = min(int(np.floor(fractions[1] * n + 0.5)), n - n_train)
            train.append(group[:n_train])
            valid.append(group[n_train:n_train + n_valid])
            test.append(group[n_train + n_valid:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(valid)), np.sort(np.concatenate(test))


def build_stream(raw, T, seed, log, split="per_year"):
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
                 duplicates_removed=int((~self_loop).sum() - len(key)), undirected_edges=int(len(key)))

    # --- 2. z-score every feature column (over all papers, label-free) -----------------------------------
    x = (x - x.mean(0)) / (x.std(0) + 1e-8)

    # --- 3. arrival: by year, random order inside a year, T equal blocks ---------------------------------
    rng = np.random.RandomState(seed)
    tie_break = rng.rand(N)                            # one random number per paper (seeded)
    order = np.lexsort((tie_break, year))              # sort by year first, then by the random number
    rank = np.empty(N, dtype=np.int64)
    rank[order] = np.arange(N)                         # rank[i] = position of paper i in the sorted list
    step_of_paper = rank * T // N + 1                  # T equal blocks -> step 1..T

    # --- 4. renumber the papers in arrival order (new id = rank) -----------------------------------------
    new_id = rank
    is_train, is_valid, is_test = (np.zeros(N, bool) for _ in range(3))
    if split == "per_year":
        tr, va, te = split_per_year(y, year, seed)      # (on the original ids, before renumbering)
    else:
        tr, va, te = raw["train"], raw["valid"], raw["test"]
    is_train[new_id[tr]] = True
    is_valid[new_id[va]] = True
    is_test[new_id[te]] = True
    x, y, year, step = x[order], y[order], year[order], step_of_paper[order]

    # --- 5. edge arrival: an edge appears when its LATER paper arrives -----------------------------------
    a, b = new_id[lo], new_id[hi]
    e_lo, e_hi = np.minimum(a, b), np.maximum(a, b)
    by_later = np.argsort(e_hi, kind="stable")
    e_lo, e_hi = e_lo[by_later], e_hi[by_later]
    n_t = np.searchsorted(step, np.arange(T + 1), side="right")    # papers with step <= t
    m_t = np.searchsorted(e_hi, n_t, side="left")                  # edges whose later paper id < n_t

    stats.update(split=split, train=int(is_train.sum()), valid=int(is_valid.sum()), test=int(is_test.sum()),
                 year_min=int(year.min()), year_max=int(year.max()), papers_per_step=int(N // T),
                 last_step_with_new_train=int(step[is_train].max()),
                 first_step_with_valid=int(step[is_valid].min()), first_step_with_test=int(step[is_test].min()))
    log.info(f"[data] {N:,} papers, {C} classes, {stats['undirected_edges']:,} undirected edges "
             f"({stats['self_loops_removed']} self-loops, {stats['duplicates_removed']:,} duplicates removed), "
             f"years {stats['year_min']}-{stats['year_max']}")
    log.info(f"[data] {split} split train/valid/test = {stats['train']:,}/{stats['valid']:,}/{stats['test']:,}; "
             f"T={T}, ~{stats['papers_per_step']:,} papers per step; new training papers until step "
             f"{stats['last_step_with_new_train']}, valid from step {stats['first_step_with_valid']}, "
             f"test from step {stats['first_step_with_test']}")
    return Stream(N, C, T, torch.from_numpy(x), y, year, is_train, is_valid, is_test, step,
                  n_t, m_t, torch.from_numpy(e_lo), torch.from_numpy(e_hi), stats)


# =============================================================================
# 4. LABELS: k per class per step, only from training papers
# =============================================================================
def reveal_scarce(st, labeled_np, n_prev, n_t, k, topup, rng):
    """k labels per class from the TRAINING papers: the papers that arrived at this step first; if a class has
    fewer than k of them, older unlabelled training papers of that class are revealed (top-up).
    Same rule as stream_egc.reveal. Returns the ids of the papers whose label is revealed now."""
    new = np.arange(n_prev, n_t)[st.is_train[n_prev:n_t]]
    old_unlabelled = np.nonzero(st.is_train[:n_prev] & ~labeled_np[:n_prev])[0]
    picks = []
    for c in range(st.C):
        candidates = new[st.y[new] == c]
        if len(candidates) >= k:
            pick = rng.choice(candidates, k, replace=False)
        else:
            pick = candidates
            if topup:
                older = old_unlabelled[st.y[old_unlabelled] == c]
                if len(older):
                    pick = np.concatenate([candidates, rng.choice(older, min(k - len(candidates), len(older)),
                                                                  replace=False)])
        picks.append(pick)
    return np.concatenate(picks).astype(np.int64)


# =============================================================================
# 5. GOODNESS MEASURES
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
    return dict(acc=(pred == true).float().mean().item(), micro_f1=micro,
                macro_f1=f1_per_class[n_true > 0].mean().item())


def fidelity_scores(prob_model, prob_full):
    """share of equal predicted classes, and mean KL(p_full || p_model)."""
    if prob_model.shape[0] == 0:
        return dict(fid=None, kl=None)
    agree = (prob_model.argmax(1) == prob_full.argmax(1)).float().mean().item()
    p, q = prob_full.clamp_min(1e-8), prob_model.clamp_min(1e-8)
    return dict(fid=agree, kl=(p * (p.log() - q.log())).sum(1).mean().item())


def mean_std(values):
    vals = [v for v in values if v is not None]
    return (float(np.mean(vals)), float(np.std(vals))) if vals else (None, None)


def megabytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors) / 2 ** 20


# =============================================================================
# 6. TRAINING AND PREDICTION WITH TIMERS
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
    """Adam + cross-entropy for a.epochs epochs. With `select`, the validation accuracy is checked every
    a.select_every epochs and the weights of the best checked epoch are kept at the end. Optimisation time and
    selection time are returned separately."""
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    train_sec = select_sec = 0.0
    best_score, best_state = -1.0, None
    for epoch in range(1, a.epochs + 1):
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
        if select is not None and (epoch % a.select_every == 0 or epoch == a.epochs):
            model.eval()
            with torch.no_grad():
                score = select(model)
            if score > best_score:
                best_score, best_state = score, {k: v.clone() for k, v in model.state_dict().items()}
            select_sec += synced_clock(device) - t1
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return dict(train=train_sec, select=select_sec)


@torch.no_grad()
def predict_timed(model, H, A_hat, device):
    model.eval()
    t0 = synced_clock(device)
    prob = F.softmax(model(H, A_hat), 1)
    pred = prob.argmax(1)
    return prob, pred, synced_clock(device) - t0


def make_selector(a, H, A_hat, y, valid_idx):
    if a.select == "none" or valid_idx.numel() == 0:
        return None                                   # train for exactly a.epochs epochs, keep the last one
    return lambda model: (model(H, A_hat)[valid_idx].argmax(1) == y[valid_idx]).float().mean().item()


# =============================================================================
# 7. CONDENSATION (GECC, setting 4: revealed labels only)
# =============================================================================
def condense(st, t, gv, H, labeled, prev, a, device):
    """G~_t from G_t with GECC. prev = G~_{t-1} (evolving, warm start) or None (from scratch)."""
    n_t = gv.n
    t0 = synced_clock(device)
    agg = gecc_aggregate(gv.A_hat, H, ALPHA, BETA, GAMMA, DEPTH)          # GECC pre-propagation on G_t
    t1 = synced_clock(device)
    lab_idx = labeled[:n_t].nonzero().squeeze(1)
    P = torch.full((n_t, st.C), 1.0 / st.C, device=device)                 # unlabelled: uniform, never used
    P[lab_idx] = F.one_hot(st.y_dev[lab_idx], st.C).float()               # revealed labels: one-hot
    budget = max(int(a.reduction_rate * n_t), st.C * GECC_ARGS.min_per_class)
    ctx = CondenseContext(agg=agg, P=P, lab_mask=labeled[:n_t], tau=2.0, budget=budget, prev=prev,
                          cls_loss=torch.full((st.C,), float("nan"), device=device), extra_restarts=0, C=st.C,
                          H=H, t=t, gv=gv, elig=torch.ones(n_t, dtype=torch.bool, device=device))
    cg = GECCCondenser(GECC_ARGS, device).condense(ctx)
    t2 = synced_clock(device)
    return cg, budget, dict(aggregate=t1 - t0, cluster=t2 - t1, condense=t2 - t0)


# =============================================================================
# 8. EVALUATION OF ALL MODELS AT ONE STEP
# =============================================================================
def score_into(rec, model_name, prob, pred, y, groups, C, prob_full=None):
    """writes <model>_<group>_<acc|micro_f1|macro_f1> (+ _fid / _kl against FULL) into rec."""
    for g, idx in groups.items():
        for k, v in classification_scores(pred[idx], y[idx], C).items():
            rec[f"{model_name}_{g}_{k}"] = v
        if prob_full is not None and g in ("unlab", "test"):
            for k, v in fidelity_scores(prob[idx], prob_full[idx]).items():
                rec[f"{model_name}_{g}_{k}"] = v


def train_condensed_gcns(cg, H, gv, select, seed, a, st, device):
    """eval_runs GCNs on a condensed graph (identity adjacency, as in GECC); returns models, probs, times."""
    models, probs, times = [], [], []
    for r in range(a.eval_runs):
        seed_everything(seed + 100 + r)
        model = GCN(H.shape[1], a.hidden, st.C).to(device)
        tt = train_gcn_timed(model, cg.feat, cg.adj, cg.labels, None, a, device, select)
        prob, pred, tp = predict_timed(model, H, gv.A_hat, device)
        models.append(model)
        probs.append((prob, pred))
        times.append(dict(train=tt["train"], select=tt["select"], predict=tp))
    return models, probs, times


def score_condensed(rec, name, probs, times, y, groups, C, prob_full):
    """mean (and std) over the eval_runs GCNs of one condensed graph."""
    runs = []
    for prob, pred in probs:
        one = {}
        score_into(one, name, prob, pred, y, groups, C, prob_full)
        runs.append(one)
    for k in runs[0]:
        rec[k], sd = mean_std([r[k] for r in runs])
        if k.endswith(("_acc", "_macro_f1", "_micro_f1")):
            rec[k + "_std"] = sd
    for k in ("train", "select", "predict"):
        rec[f"time_{name}_{k}"] = mean_std([t[k] for t in times])[0]


def evaluate_step(st, t, gv, H, labeled, cg_evo, cg_scr, frozen, seed, a, device):
    """trains FULL, EVO (and SCRATCH) at this step, lets the FROZEN models predict, scores everything."""
    n_t, y = gv.n, st.y_dev[:gv.n]
    arrived = torch.arange(n_t, device=device)
    unlab = ~labeled[:n_t]
    used_for_selection = st.is_valid_dev[:n_t] if a.select == "valid" else torch.zeros_like(unlab)
    groups = dict(unlab=arrived[unlab & ~used_for_selection],               # labels never used by the models
                  unlab_train=arrived[unlab & st.is_train_dev[:n_t]],
                  valid=arrived[st.is_valid_dev[:n_t]],
                  test=arrived[st.is_test_dev[:n_t]])
    select = make_selector(a, H, gv.A_hat, y, groups["valid"])
    lab_idx = labeled[:n_t].nonzero().squeeze(1)
    rec = {f"n_{g}": int(idx.numel()) for g, idx in groups.items()}

    # --- FULL: GCN trained on the whole graph G_t with the revealed labels (the reference) -----------------
    seed_everything(seed + 200)
    full = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
    tf = train_gcn_timed(full, H, gv.A_hat, y[lab_idx], lab_idx, a, device, select)
    prob_full, pred_full, tp = predict_timed(full, H, gv.A_hat, device)
    score_into(rec, "full", prob_full, pred_full, y, groups, st.C)
    rec.update(time_full_train=tf["train"], time_full_select=tf["select"], time_full_predict=tp,
               time_full_total=tf["train"] + tp, full_epochs_per_s=a.epochs / max(tf["train"], 1e-9))

    # --- EVO: GCN trained on the evolving condensed graph G~_t --------------------------------------------
    evo_models, probs, times = train_condensed_gcns(cg_evo, H, gv, select, seed, a, st, device)
    score_condensed(rec, "evo", probs, times, y, groups, st.C, prob_full)
    rec["evo_epochs_per_s"] = a.epochs / max(rec["time_evo_train"], 1e-9)

    # --- SCRATCH: GCN trained on a condensed graph rebuilt from scratch ------------------------------------
    if cg_scr is not None:
        _, probs, times = train_condensed_gcns(cg_scr, H, gv, select, seed, a, st, device)
        score_condensed(rec, "scratch", probs, times, y, groups, st.C, prob_full)

    # --- FROZEN models: trained once at the freeze step; created here at the freeze step itself -------------
    if t == a.freeze_step:
        frozen = dict(t=t, full=copy.deepcopy(full).cpu().state_dict(),
                      cond=[copy.deepcopy(m).cpu().state_dict() for m in evo_models],
                      train_full=rec["time_full_train"], train_cond=rec["time_evo_train"],
                      condense=None, n_lab=int(lab_idx.numel()))
        rec["freeze_here"] = True
    if frozen is not None:
        m = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
        m.load_state_dict(frozen["full"])
        prob, pred, tp = predict_timed(m, H, gv.A_hat, device)
        score_into(rec, "frozen_full", prob, pred, y, groups, st.C, prob_full)
        rec["time_frozen_full_predict"] = tp
        probs, times = [], []
        for sd in frozen["cond"]:
            m = GCN(H.shape[1], a.hidden, st.C).to(device)
            m.load_state_dict(sd)
            prob, pred, tp = predict_timed(m, H, gv.A_hat, device)
            probs.append((prob, pred))
            times.append(dict(train=0.0, select=0.0, predict=tp))
        score_condensed(rec, "frozen_cond", probs, times, y, groups, st.C, prob_full)
        rec.pop("time_frozen_cond_train"), rec.pop("time_frozen_cond_select")

    # --- DyGC paper measures and speed-ups ------------------------------------------------------------------
    for name in ("evo", "scratch", "frozen_full", "frozen_cond"):
        for m_ in ("micro_f1", "macro_f1"):
            c, f = rec.get(f"{name}_unlab_{m_}"), rec.get(f"full_unlab_{m_}")
            if c is not None and f:
                rec[f"{name}_rel_{m_}"] = 100 * c / f
    rec["dygc_train_speedup"] = rec["evo_epochs_per_s"] / rec["full_epochs_per_s"]
    return rec, frozen


# =============================================================================
# 9. CHECKPOINT, LOG, SUMMARY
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


def save_checkpoint(path, t, cg, labeled_np, reveal_rng, frozen):
    state = dict(t=t, script_version=SCRIPT_VERSION,
                 cond=dict(feat=cg.feat.cpu(), labels=cg.labels.cpu(), mass=cg.mass.cpu()),
                 labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(), frozen=frozen,
                 rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)                              # never leaves a half-written checkpoint behind


def load_checkpoint(path, device, reveal_rng):
    s = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(s["rng"]["python"])
    np.random.set_state(s["rng"]["numpy"])
    torch.set_rng_state(s["rng"]["torch"])
    if s["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["rng"]["cuda"])
    reveal_rng.set_state(s["reveal_rng"])
    c = s["cond"]
    cg = CondensedGraph(c["feat"].to(device), c["labels"].to(device), c["mass"].to(device))
    return s["t"], cg, s["labeled"], s["frozen"]


def read_steps(path, last_t=None):
    """finished steps from steps_<run>.jsonl; with last_t, lines after the checkpoint are dropped (file rewritten),
    so a step that was logged but not checkpointed is simply run again."""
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
    """final step, means of the times over the evaluated steps, means of the measures over the evaluated steps."""
    evaluated = [r for r in rows if "time_full_total" in r]
    mean = lambda k: (float(np.mean([r[k] for r in evaluated if r.get(k) is not None]))
                      if any(r.get(k) is not None for r in evaluated) else None)
    keys = sorted({k for r in evaluated for k in r if k.startswith("time_")} |
                  {f"{m}_unlab_{s}" for m in MODELS for s in ("acc", "macro_f1", "fid", "kl")} |
                  {f"{m}_test_acc" for m in MODELS} | {"speedup_evo", "speedup_scratch", "dygc_train_speedup"})
    return dict(run=run, dataset=DATASET, condenser="gecc", setting="raw_scarce", seed=seed, steps=len(rows),
                evaluated_steps=len(evaluated), minutes=round(minutes, 2), script_version=SCRIPT_VERSION,
                final=rows[-1], mean_over_evaluated_steps={k: mean(k) for k in keys})


def write_summary_csv(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "summary_*.json"))):
        s = json.load(open(path))
        row = dict(run=s["run"], seed=s["seed"], steps=s["steps"], minutes=s["minutes"])
        f = s["final"]
        for k in ["n", "n_lab", "n_unlab", "n_syn", "storage_ratio", "speedup_evo", "speedup_scratch"] + \
                 [f"{m}_unlab_acc" for m in MODELS] + [f"{m}_unlab_macro_f1" for m in MODELS] + \
                 [f"{m}_unlab_fid" for m in MODELS[1:]] + [f"{m}_test_acc" for m in MODELS]:
            row[f"final_{k}"] = f.get(k)
        for k, v in s["mean_over_evaluated_steps"].items():
            row[f"mean_{k}"] = v
        rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(results, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def run_files(out, name):
    """paths of the result files of one run; every file carries the run name. Files written by an older version
    of this script (config.json, steps.jsonl, state.pt, summary.json) are renamed, so their run can resume."""
    paths = dict(config=f"config_{name}.json", steps=f"steps_{name}.jsonl", state=f"state_{name}.pt",
                 summary=f"summary_{name}.json", log=f"log_{name}.txt", done="DONE")
    paths = {k: os.path.join(out, f) for k, f in paths.items()}
    for key, old in dict(config="config.json", steps="steps.jsonl", state="state.pt", summary="summary.json").items():
        old = os.path.join(out, old)
        if os.path.exists(old) and not os.path.exists(paths[key]):
            os.replace(old, paths[key])
    return paths


def status(results, name):
    d = os.path.join(results, name)
    if not os.path.isdir(d):
        return "todo"
    paths = run_files(d, name)
    if os.path.exists(paths["done"]):
        return "DONE"
    if os.path.exists(paths["state"]):
        return f"partial ({len(read_steps(paths['steps']))} steps done)"
    return "todo"


def step_line(r):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = (f"[t={r['t']:03d}] n={r['n']:,} lab={r['n_lab']:,} G~={r['n_syn']}/{r['budget']} "
         f"build evo {r['time_evo_condense']:.2f}s" +
         (f" scr {r['time_scratch_condense']:.2f}s" if "time_scratch_condense" in r else ""))
    if "time_full_total" in r:
        accs = " ".join(f"{SHORT[m]} {pc(r.get(f'{m}_unlab_acc'))}" for m in MODELS if f"{m}_unlab_acc" in r)
        s += (f" | unlab({r['n_unlab']:,}) acc {accs} | fid G~evo {pc(r.get('evo_unlab_fid'))}"
              f" frozG {pc(r.get('frozen_full_unlab_fid'))}"
              f" | time G {r['time_full_total']:.2f}s G~evo {r['time_evo_total']:.2f}s ({r['speedup_evo']:.1f}x)")
    return s


# =============================================================================
# 10. ONE RUN (one seed)
# =============================================================================
def run(a, seed, raw):
    name = run_name(a, seed)
    out = os.path.join(a.results, name)
    os.makedirs(out, exist_ok=True)
    paths = run_files(out, name)
    log = make_logger(paths["log"])
    device = torch.device(a.device)

    # --- never mix a run folder with different arguments --------------------------------------------------
    if os.path.exists(paths["config"]):
        old = json.load(open(paths["config"]))["args"]
        diff = {k: (old.get(k, OLD_DEFAULTS.get(k)), getattr(a, k)) for k in RESUME_KEYS
                if old.get(k, OLD_DEFAULTS.get(k)) != getattr(a, k)}
        if diff:
            log.info(f"[stop] {name} was started with other arguments {diff}; use another --results folder")
            sys.exit(2)

    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  stream_egc from {EGC_DIR}")
    seed_everything(seed)
    st = build_stream(raw, a.T, seed, log, a.split)
    st.y_dev = torch.from_numpy(st.y).to(device)
    st.is_train_dev, st.is_valid_dev, st.is_test_dev = (torch.from_numpy(m).to(device)
                                                        for m in (st.is_train, st.is_valid, st.is_test))
    x_dev, e_lo, e_hi = st.x.to(device), st.e_lo.to(device), st.e_hi.to(device)
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "seeds"}, seed=seed, data=st.stats,
                   gecc=dict(alpha=ALPHA, beta=BETA, gamma=GAMMA, depth=DEPTH, **vars(GECC_ARGS)),
                   script_version=SCRIPT_VERSION), open(paths["config"], "w"), indent=1)

    # --- untimed warm-up: one throw-away condensation + GCN step on G_1, so that one-off start-up costs (lazy
    #     initialisation of CUDA kernels / memory pools) are not counted in the times of step 1 ----------------
    n1, m1 = int(st.n_t[1]), int(st.m_t[1])
    gv1 = GraphView(e_lo[:m1], e_hi[:m1], n1)
    warm_lab = torch.zeros(st.N, dtype=torch.bool, device=device)
    warm_lab[torch.arange(n1, device=device)[st.is_train_dev[:n1]][:200]] = True
    warm_cg, _, _ = condense(st, 1, gv1, x_dev[:n1], warm_lab, None, a, device)
    warm_gcn = GCN(st.x.shape[1], a.hidden, st.C).to(device)
    F.cross_entropy(warm_gcn(x_dev[:n1], gv1.A_hat), st.y_dev[:n1]).backward()
    del gv1, warm_lab, warm_cg, warm_gcn
    seed_everything(seed)                                      # the warm-up leaves no trace in the random numbers

    # --- start or resume ----------------------------------------------------------------------------------
    reveal_rng = np.random.RandomState(seed + 1)                # which papers get their label revealed
    start, cg_evo, labeled_np, frozen = 1, None, np.zeros(st.N, bool), None
    if os.path.exists(paths["state"]):
        last_t, cg_evo, labeled_np, frozen = load_checkpoint(paths["state"], device, reveal_rng)
        done_rows = read_steps(paths["steps"], last_t)
        start = last_t + 1
        log.info(f"[resume] {len(done_rows)} steps already done -> continuing at step {start}")
    else:
        read_steps(paths["steps"], 0)                          # a steps file without checkpoint is cleared
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    for t in range(start, a.T + 1):
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        gv = GraphView(e_lo[:m_t], e_hi[:m_t], n_t)                       # G_t (its edges are a prefix)
        H = x_dev[:n_t]

        # labels revealed at this step (scarce: k per class)
        new_lab = reveal_scarce(st, labeled_np, n_prev, n_t, a.k_labels, a.topup, reveal_rng)
        labeled_np[new_lab] = True
        labeled[torch.from_numpy(new_lab).to(device)] = True

        # evolving G~_t (warm start from G~_{t-1}) and, for part ii-2, G~_t from scratch
        cg_evo, budget, t_evo = condense(st, t, gv, H, labeled, cg_evo, a, device)
        cg_scr, t_scr = None, None
        if a.scratch:
            cg_scr, _, t_scr = condense(st, t, gv, H, labeled, None, a, device)
        rec = dict(t=t, n=n_t, m=m_t, new_papers=n_t - n_prev, years=[int(st.year[n_prev]), int(st.year[n_t - 1])],
                   n_lab=int(labeled_np[:n_t].sum()), n_new_lab=int(len(new_lab)), budget=budget,
                   n_syn=int(cg_evo.feat.shape[0]), time_evo_aggregate=t_evo["aggregate"],
                   time_evo_cluster=t_evo["cluster"], time_evo_condense=t_evo["condense"],
                   storage_full_mb=megabytes(H, gv.lo, gv.hi), storage_evo_mb=megabytes(cg_evo.feat, cg_evo.labels))
        rec["storage_ratio"] = rec["storage_evo_mb"] / rec["storage_full_mb"]
        if cg_scr is not None:
            rec.update(n_syn_scratch=int(cg_scr.feat.shape[0]), time_scratch_cluster=t_scr["cluster"],
                       time_scratch_condense=t_scr["condense"])

        if t % a.eval_every == 0 or t == a.T or t == a.freeze_step:
            ev, frozen = evaluate_step(st, t, gv, H, labeled, cg_evo, cg_scr, frozen, seed, a, device)
            rec.update(ev)
            rec["time_evo_total"] = rec["time_evo_condense"] + rec["time_evo_train"] + rec["time_evo_predict"]
            rec["speedup_evo"] = rec["time_full_total"] / max(rec["time_evo_total"], 1e-9)
            if cg_scr is not None:
                rec["time_scratch_total"] = (rec["time_scratch_condense"] + rec["time_scratch_train"]
                                             + rec["time_scratch_predict"])
                rec["speedup_scratch"] = rec["time_full_total"] / max(rec["time_scratch_total"], 1e-9)
            if rec.get("freeze_here"):                                     # one-off cost of the frozen models
                frozen["condense"] = rec["time_evo_condense"]
                rec.update(freeze_train_full=frozen["train_full"], freeze_train_cond=frozen["train_cond"],
                           freeze_condense=frozen["condense"], freeze_n_lab=frozen["n_lab"])
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:                              # 1) the step's results
            fh.write(json.dumps(rec) + "\n")
        save_checkpoint(paths["state"], t, cg_evo, labeled_np, reveal_rng, frozen)   # 2) then the checkpoint
        log.info(step_line(rec))

    rows = read_steps(paths["steps"])
    json.dump(summarise(rows, name, seed, (time.time() - t_run) / 60), open(paths["summary"], "w"), indent=1)
    open(paths["done"], "w").close()
    write_summary_csv(a.results)
    log.info(f"[done] {name} -> {paths['summary']}")


# =============================================================================
# 11. MAIN: all seeds, skipping finished runs
# =============================================================================
def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    names = [run_name(a, s) for s in a.seeds]
    if a.list:
        for n in names:
            print(f"  {n:60s} {status(a.results, n)}")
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
