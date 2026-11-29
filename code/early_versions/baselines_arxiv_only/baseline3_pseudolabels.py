#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline3_pseudolabels.py - Baseline 3: PSEUDO-LABELS FROM THE EXPERT ENSEMBLE (ogbn-arxiv-real, scarce labels)
==============================================================================================================
Aim (notes, 9 Nov 2026, page B3)
  (i)   check whether pseudo-labelling actually improves the quality of the condensed graph (the predictions of
        the GCN trained on it), and do the same on the original graph;
  (ii)  check whether it is too time-consuming;
  (iii) check whether the expert ensemble is efficient (better than other pseudo-labelling methods).
To do (same page)
  (i)   at each time step compare the GCNs trained on condensed graphs made WITHOUT pseudo-labels and WITH
        pseudo-labels; record the time taken and compare it with the time taken to build G~_t;
  (ii)  compare the expert ensemble with other pseudo-labelling methods (accuracy and time);
  (iii) repeat (i) and (ii) on the original graph.

Pseudo-labelling methods = chains. Every chain has its OWN evolving condensed graph (GECC, warm start from its
own G~_{t-1}), so its pseudo-labels shape its own condensed graph over time.
  none          revealed labels only (setting 4)                                          -> what to beat
  ensemble      lp + ls + cond_gcn + cond_proto, hedge weights, threshold tau (setting 7, as in stream_egc.py)
  lp, ls, cond_gcn, cond_proto
                each expert ALONE, with the same combiner machinery (temperature, prequential threshold tau)
                -> is the ensemble better than each of its components?
  self_training Li, Han & Wu (AAAI 2018): a GCN trained on G_t with the revealed labels (the teacher) labels the
                unlabelled papers; the most confident ones of every predicted class become pseudo-labels. By
                default it takes as many pseudo-labels as the ensemble selected at that step (--st_per_class 0),
                so the two are compared at the same coverage.
  oracle        the SAME papers the ensemble selected, with their TRUE labels: the upper bound of what better
                pseudo-labels could give (it separates "too few pseudo-labels" from "wrong pseudo-labels")
  --light keeps only none, ensemble, self_training and oracle; the single experts are then still judged by the
  quality of their pseudo-labels inside the ensemble (level 1 below), but get no condensed graph of their own.

Everything else is identical to baseline1.py (its functions are imported; baseline1.py is not changed): the
ogbn-arxiv-real stream (year order, 100 steps), per-year split, scarce labels (k = 1 per class per step, top-up),
raw features, best epoch on the arrived validation papers.

Level 1 - quality of the pseudo-labels themselves (every step, every method; true labels used only to score)
  pl_n, pl_cov (share of unlabelled papers that got a pseudo-label), pl_prec (share of correct pseudo-labels),
  pl_acc / pl_macro_f1 (argmax of the method on ALL unlabelled papers), pl_ece (calibration error), tau;
  for the ensemble also every expert's own argmax accuracy and its coverage / precision at the ensemble's tau,
  and the hedge weights.
Level 2 - effect on the models (every --eval_every steps)
  <m>_cond_*   eval_runs GCNs trained on the chain's condensed graph G~_t, predicting on G_t
  <m>_full_*   one GCN trained on G_t with the revealed labels (weight w_lab = 3) + the chain's pseudo-labels
               (weight = confidence; oracle: 1), for none, ensemble, self_training, oracle (note (iii))
  groups       unlab        arrived unlabelled papers whose labels the models never use (MAIN)
               unlab_train / valid / test   as in baseline 1
               pl           the main-group papers this method pseudo-labelled  (mostly = pseudo-label quality)
               nopl         the main-group papers it did not pseudo-label
               shared       the main-group papers NO method pseudo-labelled: every method is scored on exactly
                            the same papers, none of which got a label or pseudo-label -> fair comparison
               shared_ens   the main-group papers the ENSEMBLE did not pseudo-label (fallback when "shared"
                            becomes small because one method pseudo-labels almost everything; n_shared tells)
  measures     acc, micro_f1, macro_f1; fid / kl of <m>_cond against <m>_full (where <m>_full exists)
Times (seconds, GPU synchronised)
  time_aggregate                 GECC feature aggregation on G_t (shared by all chains)
  time_expert_lp / _ls           label propagation / LaplacianShot (both passes; shared by the chains using them)
  time_<m>_pseudo                making the pseudo-labels of method m (its experts + combiner + threshold;
                                 self_training: training + predicting with the teacher GCN)
  time_<m>_condfit               training the cond_gcn expert on G~_t for the next step (chains with cond_gcn)
  time_<m>_cluster, time_<m>_condense (= aggregate + cluster)
  time_<m>_cond_train / _select / _predict, time_<m>_full_train / _select / _predict
  time_<m>_cond_total = pseudo + condfit + condense + train + predict
  time_<m>_full_total = pseudo + train + predict           (selection is never part of a total)

Output   <results>/<run>/   run = e.g. ogbn-arxiv-real_pseudo_full_scarce_k1_peryear_sel-valid_T100_s1
  config_<run>.json, steps_<run>.jsonl (one line per finished step), state_<run>.pt (checkpoint after every step:
  every chain's G~_t, cond_gcn expert, hedge weights and prequential buffer, revealed labels, random states),
  log_<run>.txt, summary_<run>.json, DONE;   <results>/summary.csv
Resume   run the same command again: finished runs are skipped, an unfinished run continues after its last step.

Usage
  python baseline3_pseudolabels.py                                  # full version, seed 1
  python baseline3_pseudolabels.py --light                          # none, ensemble, self_training, oracle
  python baseline3_pseudolabels.py --eval_every 5 --select_every 5  # recommended: ~4x faster
Needs baseline1.py next to this file and stream_egc.py next to it or in ../egc.
"""

import argparse
import csv
import glob
import json
import math
import os
import random
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import baseline1 as B1                                                       # noqa: E402 (also finds stream_egc.py)
from baseline1 import (classification_scores, fidelity_scores, make_logger, make_selector, mean_std,  # noqa: E402
                       predict_timed, read_steps, reveal_scarce, run_files, seed_everything, status, synced_clock)
from stream_egc import (GCN, CondenseContext, CondensedGraph, CondExpert, Combiner, ExpertBuffer,  # noqa: E402
                        GECCCondenser, GraphView, KNNCache, gecc_aggregate, label_propagation, laplacian_shot,
                        proto_expert)

SCRIPT_VERSION = "2026-11-15a"
DATASET = "ogbn-arxiv-real"
EXPERTS = ["lp", "ls", "cond_gcn", "cond_proto"]
FULL_METHODS = ["none", "ensemble", "lp", "ls", "cond_gcn", "cond_proto", "self_training", "oracle"]
LIGHT_METHODS = ["none", "ensemble", "self_training", "oracle"]
WITH_FULL_GCN = ["none", "ensemble", "self_training", "oracle"]          # note (iii): also on the original graph
BASE_GROUPS = ["unlab", "unlab_train", "valid", "test"]


# =============================================================================
# 1. ARGUMENTS
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = os.path.join(os.path.dirname(HERE), "egc", "data")
    p.add_argument("--data", default=default_data if os.path.isdir(default_data) else os.path.join(HERE, "data"))
    p.add_argument("--results", default=os.path.join(HERE, "results", "baseline3"))
    p.add_argument("--seeds", default="1")
    p.add_argument("--light", action="store_true",
                   help="only none, ensemble, self_training, oracle (no condensed graph per single expert)")
    p.add_argument("--st_per_class", type=int, default=0,
                   help="self-training: pseudo-labels per predicted class; 0 = as many in total as the ensemble")
    # --- stream, labels, split, condensation, GCNs: same meaning and defaults as baseline1.py ---
    p.add_argument("--split", choices=["per_year", "ogb"], default="per_year")
    p.add_argument("--T", type=int, default=100)
    p.add_argument("--k_labels", type=int, default=1)
    p.add_argument("--topup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--reduction_rate", type=float, default=B1.PRESETS["ogbn-arxiv-real"][5])
    p.add_argument("--select", choices=["valid", "none"], default="valid")
    p.add_argument("--select_every", type=int, default=1)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--eval_runs", type=int, default=3)
    p.add_argument("--eval_every", type=int, default=1,
                   help="train and score the GCNs every k steps (pseudo-labels and every G~_t are made every step)")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    a.methods = LIGHT_METHODS if a.light else FULL_METHODS
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    return a


# experts and combiner: the defaults of stream_egc.py (the 9-setting runs)
EXPERT_ARGS = SimpleNamespace(lp_alpha=0.9, lp_iters=30, lp_eps=0.05, ls_knn=10, ls_lambda=2.0, ls_tau=0.1,
                              ls_iters=20, proto_tau=0.5, combiner="hedge", fixed_w=None, hedge_beta=5.0, share=0.05,
                              stack_l2=0.1, buffer_decay=0.97, thr_target=0.8, thr_min=0.5, thr_max=0.95,
                              thr_init=0.7, cond_epochs=200, cond_epochs_warm=100, hidden=128, lr=0.01, wd=5e-4,
                              mass_weighted=True, w_lab=3.0)

RESUME_KEYS = ["light", "st_per_class", "split", "T", "k_labels", "topup", "reduction_rate", "select",
               "select_every", "epochs", "hidden", "lr", "wd", "eval_runs", "eval_every"]


def run_name(a, seed):
    tags = "_peryear" if a.split == "per_year" else ""
    tags += "" if a.select == "none" else f"_sel-{a.select}" + ("" if a.select_every == 1 else str(a.select_every))
    tags += "" if a.st_per_class == 0 else f"_st{a.st_per_class}"
    return f"{DATASET}_pseudo_{'light' if a.light else 'full'}_scarce_k{a.k_labels}{tags}_T{a.T}_s{seed}"


# =============================================================================
# 2. A CHAIN = one pseudo-labelling method with its own evolving condensed graph
# =============================================================================
class Chain:
    def __init__(self, name, C, device):
        self.name = name
        self.experts = EXPERTS if name == "ensemble" else ([name] if name in EXPERTS else [])
        self.cg = None                                                  # its G~_{t-1}, then G~_t
        self.cond_model = CondExpert(EXPERT_ARGS, C, device) if "cond_gcn" in self.experts else None
        self.combiner = Combiner(self.experts, EXPERT_ARGS, device) if self.experts else None
        self.buffer = ExpertBuffer() if self.experts else None
        self.P, self.tau, self.sel, self.elig, self.Pe = None, None, None, None, None   # this step's

    def state(self):
        s = dict(cg=None if self.cg is None else dict(feat=self.cg.feat.cpu(), labels=self.cg.labels.cpu(),
                                                      mass=self.cg.mass.cpu()))
        if self.cond_model is not None and self.cond_model.model is not None:
            s["cond_model"] = dict(d=self.cond_model.model.d,
                                   weights={k: v.cpu() for k, v in self.cond_model.model.state_dict().items()})
        if self.combiner is not None:
            s["combiner"] = dict(w=self.combiner.w.cpu(), logT=self.combiner.logT)
            s["buffer"] = dict(P=[p.cpu() for p in self.buffer.P], y=[v.cpu() for v in self.buffer.y],
                               t=[v.cpu() for v in self.buffer.t])
        return s

    def load(self, s, C, device):
        if s["cg"] is not None:
            c = s["cg"]
            self.cg = CondensedGraph(c["feat"].to(device), c["labels"].to(device), c["mass"].to(device))
        if "cond_model" in s:
            self.cond_model.model = GCN(s["cond_model"]["d"], EXPERT_ARGS.hidden, C).to(device)
            self.cond_model.model.load_state_dict(s["cond_model"]["weights"])
        if "combiner" in s:
            self.combiner.w, self.combiner.logT = s["combiner"]["w"].to(device), s["combiner"]["logT"]
            self.buffer.P = [p.to(device) for p in s["buffer"]["P"]]
            self.buffer.y = [v.to(device) for v in s["buffer"]["y"]]
            self.buffer.t = [v.to(device) for v in s["buffer"]["t"]]


def chain_expert_probs(ch, shared, H, agg, gv, C, device, times):
    """the probabilities of the chain's experts on G_t. lp / ls are shared by all chains (computed once);
    cond_gcn / cond_proto use the chain's own G~_{t-1} and exist only once that is there."""
    out = {e: shared[e] for e in ch.experts if e in shared}
    if ch.cg is not None:
        if "cond_gcn" in ch.experts:
            t0 = synced_clock(device)
            out["cond_gcn"] = ch.cond_model.predict(H, gv.A_hat)
            times["pseudo"] += synced_clock(device) - t0
        if "cond_proto" in ch.experts:
            t0 = synced_clock(device)
            out["cond_proto"] = proto_expert(agg, ch.cg, C, EXPERT_ARGS.proto_tau)
            times["pseudo"] += synced_clock(device) - t0
    return out


def shared_experts(names, agg, gv, lab_idx, lab_y, C, knn, t, device, times):
    """label propagation and LaplacianShot on G_t with the given labels (once for all chains)."""
    out = {}
    if lab_idx.numel() == 0:
        return out
    if "lp" in names:
        t0 = synced_clock(device)
        out["lp"] = label_propagation(gv.A_hat, lab_idx, lab_y, C, EXPERT_ARGS.lp_alpha, EXPERT_ARGS.lp_iters,
                                      EXPERT_ARGS.lp_eps)
        times["lp"] += synced_clock(device) - t0
    if "ls" in names:
        t0 = synced_clock(device)
        ki, kw = knn.get(agg, t, EXPERT_ARGS.ls_knn)                     # kNN graph of the aggregated features
        out["ls"] = laplacian_shot(agg, lab_idx, lab_y, C, ki, kw, EXPERT_ARGS.ls_lambda, EXPERT_ARGS.ls_tau,
                                   EXPERT_ARGS.ls_iters)
        times["ls"] += synced_clock(device) - t0
    return out


# =============================================================================
# 3. TRAINING (timed, optional per-node weights) AND MEASURES
# =============================================================================
def train_gcn_timed(model, x, adj, y, idx, w, a, device, select=None):
    """Adam + (weighted) cross-entropy for a.epochs epochs; with `select` the best checked epoch is kept."""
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
        loss = F.cross_entropy(out, y, reduction="none")
        loss = (loss * w).sum() / w.sum() if w is not None else loss.mean()
        loss.backward()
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


def expected_calibration_error(prob, true, bins=15):
    conf, pred = prob.max(1)
    ok = (pred == true).float()
    b = (conf * bins).long().clamp(max=bins - 1)
    return float(sum((b == i).float().mean() * (ok[b == i].mean() - conf[b == i].mean()).abs()
                     for i in range(bins) if (b == i).any()))


def pseudo_label_quality(rec, name, P, sel, unl, y, C, tau):
    """level 1: quality of the method's pseudo-labels against the hidden truth (scoring only)."""
    rec[f"{name}_pl_n"] = int(sel.sum())
    rec[f"{name}_pl_tau"] = None if tau is None or tau > 1 else float(tau)
    if P is None or not unl.any():
        return
    conf, pred = P.max(1)
    rec[f"{name}_pl_cov"] = sel.float().sum().item() / max(int(unl.sum()), 1)
    rec[f"{name}_pl_prec"] = (pred[sel] == y[sel]).float().mean().item() if sel.any() else None
    s = classification_scores(pred[unl], y[unl], C)
    rec[f"{name}_pl_acc"], rec[f"{name}_pl_macro_f1"] = s["acc"], s["macro_f1"]
    rec[f"{name}_pl_ece"] = expected_calibration_error(P[unl], y[unl])


def score_into(rec, name, prob, pred, y, groups, C, prob_ref=None):
    for g, idx in groups.items():
        for k, v in classification_scores(pred[idx], y[idx], C).items():
            rec[f"{name}_{g}_{k}"] = v
        if prob_ref is not None and g in ("unlab", "shared", "shared_ens"):
            for k, v in fidelity_scores(prob[idx], prob_ref[idx]).items():
                rec[f"{name}_{g}_{k}"] = v


# =============================================================================
# 4. ONE TIME STEP
# =============================================================================
def make_pseudo_labels(chains, st, gv, H, agg, labeled, lab_idx, unl, shared2, teacher_prob, a, device, T_):
    """sets P, tau, sel, elig of every chain for this step (after the labels of this step are revealed)."""
    n_t, C = gv.n, st.C
    uniform = torch.full((n_t, C), 1.0 / C, device=device)
    onehot = F.one_hot(st.y_dev[lab_idx], C).float()
    everyone = torch.ones(n_t, dtype=torch.bool, device=device)
    ens = chains.get("ensemble")
    for name, ch in chains.items():
        if not ch.experts:
            continue
        Pe2 = chain_expert_probs(ch, shared2, H, agg, gv, C, device, T_[name])
        t0 = synced_clock(device)
        if Pe2:
            P = ch.combiner.mix(Pe2)
            P[lab_idx] = onehot
            tau = ch.combiner.threshold(ch.buffer, int(st.cur_t))
        else:                                                    # cond experts before the first G~ exists
            P, tau = uniform.clone(), 2.0
            P[lab_idx] = onehot
        ch.P, ch.tau, ch.elig, ch.Pe = P, tau, everyone, Pe2
        ch.sel = unl & (P.max(1).values >= tau)
        T_[name]["pseudo"] += synced_clock(device) - t0

    if "none" in chains:
        P = uniform.clone()
        P[lab_idx] = onehot
        ch = chains["none"]
        ch.P, ch.tau, ch.elig, ch.sel = P, 2.0, everyone, torch.zeros(n_t, dtype=torch.bool, device=device)

    if "oracle" in chains:                                      # ensemble's papers, true labels
        P = ens.P.clone()
        P[ens.sel] = F.one_hot(st.y_dev[:n_t][ens.sel], C).float()
        ch = chains["oracle"]
        ch.P, ch.tau, ch.elig, ch.sel = P, ens.tau, everyone, ens.sel.clone()

    if "self_training" in chains:                               # most confident teacher predictions per class
        t0 = synced_clock(device)
        conf, pred = teacher_prob.max(1)
        n_wanted = a.st_per_class if a.st_per_class > 0 else math.ceil(int(ens.sel.sum()) / C)
        sel = torch.zeros(n_t, dtype=torch.bool, device=device)
        if n_wanted > 0:
            for c in range(C):
                cand = (unl & (pred == c)).nonzero().squeeze(1)
                if cand.numel():
                    sel[cand[conf[cand].topk(min(n_wanted, cand.numel())).indices]] = True
        P = teacher_prob.clone()
        P[lab_idx] = onehot
        ch = chains["self_training"]
        ch.P, ch.tau, ch.sel = P, 0.0, sel
        ch.elig = sel | labeled[:n_t]                           # only the selected unlabelled papers may enter G~
        T_["self_training"]["pseudo"] += synced_clock(device) - t0


def condense_chain(ch, st, t, gv, H, agg, labeled, a, device):
    budget = max(int(a.reduction_rate * gv.n), st.C * B1.GECC_ARGS.min_per_class)
    t0 = synced_clock(device)
    ctx = CondenseContext(agg=agg, P=ch.P, lab_mask=labeled[:gv.n], tau=ch.tau, budget=budget, prev=ch.cg,
                          cls_loss=torch.full((st.C,), float("nan"), device=device), extra_restarts=0, C=st.C,
                          H=H, t=t, gv=gv, elig=ch.elig)
    cg = GECCCondenser(B1.GECC_ARGS, device).condense(ctx)
    return cg, budget, synced_clock(device) - t0


def evaluate_chain(rec, name, ch, st, gv, H, groups, select, lab_idx, y, seed, a, device, full_prob):
    """eval_runs GCNs on the chain's G~_t (and, for the chains of note (iii), their full-graph GCN is passed in
    as full_prob for the fidelity)."""
    runs, times = [], []
    for r in range(a.eval_runs):
        seed_everything(seed + 100 + r)
        model = GCN(H.shape[1], a.hidden, st.C).to(device)
        tc = train_gcn_timed(model, ch.cg.feat, ch.cg.adj, ch.cg.labels, None, None, a, device, select)
        prob, pred, tp = predict_timed(model, H, gv.A_hat, device)
        one = {}
        score_into(one, f"{name}_cond", prob, pred, y, groups, st.C, full_prob)
        runs.append(one)
        times.append((tc["train"], tc["select"], tp))
    for k in runs[0]:
        rec[k], sd = mean_std([r_[k] for r_ in runs])
        if k.endswith(("_acc", "_macro_f1", "_micro_f1")):
            rec[k + "_std"] = sd
    for i, part in enumerate(("train", "select", "predict")):
        rec[f"time_{name}_cond_{part}"] = float(np.mean([t_[i] for t_ in times]))


def train_full(st, gv, H, lab_idx, ch, select, seed, a, device):
    """GCN on G_t with the revealed labels (weight w_lab) + the chain's pseudo-labels (weight = confidence).
    ch = None: revealed labels only (the "none" GCN, which is also the self-training teacher)."""
    if ch is None or ch.sel is None or not ch.sel.any():
        idx, yl, w = lab_idx, st.y_dev[lab_idx], None
    else:
        ps = ch.sel.nonzero().squeeze(1)
        conf, pred = ch.P.max(1)
        idx = torch.cat([lab_idx, ps])
        yl = torch.cat([st.y_dev[lab_idx], pred[ps]])
        w = torch.cat([torch.full((lab_idx.numel(),), EXPERT_ARGS.w_lab, device=device), conf[ps]])
    seed_everything(seed + 200)
    model = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
    tf = train_gcn_timed(model, H, gv.A_hat, yl, idx, w, a, device, select)
    prob, pred_all, tp = predict_timed(model, H, gv.A_hat, device)
    return prob, pred_all, tf, tp


def step_line(r, methods):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = f"[t={r['t']:03d}] n={r['n']:,} lab={r['n_lab']:,} | pseudo n/prec:"
    s += "".join(f" {m} {r.get(f'{m}_pl_n', 0)}/{pc(r.get(f'{m}_pl_prec'))}" for m in methods
                 if m not in ("none", "oracle"))
    if "n_unlab" in r:
        sh = "shared" if r["n_shared"] >= 100 else "shared_ens"         # fall back when "shared" is tiny
        s += f" | G~ acc unlab({r['n_unlab']:,})/{sh}({r['n_' + sh]:,}):"
        s += "".join(f" {m} {pc(r.get(f'{m}_cond_unlab_acc'))}/{pc(r.get(f'{m}_cond_{sh}_acc'))}" for m in methods)
    return s


# =============================================================================
# 5. CHECKPOINT
# =============================================================================
def save_checkpoint(path, t, chains, labeled_np, reveal_rng):
    state = dict(t=t, script_version=SCRIPT_VERSION, labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(),
                 chains={n: ch.state() for n, ch in chains.items()},
                 rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, chains, C, device, reveal_rng):
    s = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(s["rng"]["python"])
    np.random.set_state(s["rng"]["numpy"])
    torch.set_rng_state(s["rng"]["torch"])
    if s["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["rng"]["cuda"])
    reveal_rng.set_state(s["reveal_rng"])
    for n, ch in chains.items():
        ch.load(s["chains"][n], C, device)
    return s["t"], s["labeled"]


# =============================================================================
# 6. ONE RUN (one seed)
# =============================================================================
def run(a, seed, raw):
    name = run_name(a, seed)
    out = os.path.join(a.results, name)
    os.makedirs(out, exist_ok=True)
    paths = run_files(out, name)
    log = make_logger(paths["log"])
    device = torch.device(a.device)
    if os.path.exists(paths["config"]):
        old = json.load(open(paths["config"]))["args"]
        diff = {k: (old.get(k), getattr(a, k)) for k in RESUME_KEYS if old.get(k) != getattr(a, k)}
        if diff:
            log.info(f"[stop] {name} was started with other arguments {diff}; use another --results folder")
            sys.exit(2)

    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  methods {a.methods}")
    seed_everything(seed)
    st = B1.build_stream(raw, a.T, seed, log, a.split)
    st.y_dev = torch.from_numpy(st.y).to(device)
    st.is_train_dev, st.is_valid_dev, st.is_test_dev = (torch.from_numpy(m).to(device)
                                                        for m in (st.is_train, st.is_valid, st.is_test))
    x_dev, e_lo, e_hi = st.x.to(device), st.e_lo.to(device), st.e_hi.to(device)
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "seeds"}, seed=seed, data=st.stats,
                   experts=vars(EXPERT_ARGS), script_version=SCRIPT_VERSION), open(paths["config"], "w"), indent=1)

    chains = {m: Chain(m, st.C, device) for m in a.methods}
    expert_names = sorted({e for ch in chains.values() for e in ch.experts})
    knn = KNNCache()
    reveal_rng = np.random.RandomState(seed + 1)
    start, labeled_np = 1, np.zeros(st.N, bool)
    if os.path.exists(paths["state"]):
        last_t, labeled_np = load_checkpoint(paths["state"], chains, st.C, device, reveal_rng)
        done = read_steps(paths["steps"], last_t)
        start = last_t + 1
        log.info(f"[resume] {len(done)} steps already done -> continuing at step {start}")
    else:
        read_steps(paths["steps"], 0)
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    for t in range(start, a.T + 1):
        t_step = time.time()
        st.cur_t = t
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        gv = GraphView(e_lo[:m_t], e_hi[:m_t], n_t)
        H = x_dev[:n_t]
        y = st.y_dev[:n_t]
        T_ = {m: dict(pseudo=0.0, condfit=0.0) for m in a.methods}
        shared_t = dict(lp=0.0, ls=0.0)
        rec = dict(t=t, n=n_t, m=m_t, years=[int(st.year[n_prev]), int(st.year[n_t - 1])])

        t0 = synced_clock(device)
        agg = gecc_aggregate(gv.A_hat, H, B1.ALPHA, B1.BETA, B1.GAMMA, B1.DEPTH)      # shared by all chains
        rec["time_aggregate"] = synced_clock(device) - t0

        # --- 1. experts BEFORE this step's labels (prequential: they predict the labels about to be revealed) --
        lab_prev = labeled[:n_t].nonzero().squeeze(1)
        shared1 = shared_experts(expert_names, agg, gv, lab_prev, y[lab_prev], st.C, knn, t, device, shared_t)
        Pe1 = {m: chain_expert_probs(ch, shared1, H, agg, gv, st.C, device, T_[m])
               for m, ch in chains.items() if ch.experts and lab_prev.numel() and ch.cg is not None}

        # --- 2. reveal this step's labels; prequential loss -> hedge weights (as in stream_egc.py) ------------
        new_lab = reveal_scarce(st, labeled_np, n_prev, n_t, a.k_labels, a.topup, reveal_rng)
        rev = torch.from_numpy(new_lab).to(device)
        fresh = rev[rev >= n_prev]
        for m, P1 in Pe1.items():
            ch = chains[m]
            if fresh.numel() and all(e in P1 for e in ch.experts):
                t0 = synced_clock(device)
                ch.buffer.add(torch.stack([P1[e][fresh] for e in ch.experts], 1), st.y_dev[fresh], t)
                ch.combiner.refit(ch.buffer, t)
                T_[m]["pseudo"] += synced_clock(device) - t0
        labeled_np[new_lab] = True
        labeled[rev] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        unl = ~labeled[:n_t]                                       # papers that may get a pseudo-label
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(len(new_lab)))

        # --- 3. teacher GCN on G_t (= the "none" full-graph GCN; needed every step by self-training) ---------
        valid_idx = torch.arange(n_t, device=device)[st.is_valid_dev[:n_t]]
        select = make_selector(a, H, gv.A_hat, y, valid_idx)
        teacher = None
        if "self_training" in chains:
            teacher = train_full(st, gv, H, lab_idx, None, select, seed, a, device)
            T_["self_training"]["pseudo"] += teacher[2]["train"] + teacher[3]

        # --- 4. pseudo-labels of every chain, with labels <= t ----------------------------------------------
        shared2 = shared_experts(expert_names, agg, gv, lab_idx, y[lab_idx], st.C, knn, t, device, shared_t)
        make_pseudo_labels(chains, st, gv, H, agg, labeled, lab_idx, unl, shared2,
                           teacher[0] if teacher else None, a, device, T_)
        for e in ("lp", "ls"):
            rec[f"time_expert_{e}"] = shared_t[e]
            for m, ch in chains.items():
                if e in ch.experts:
                    T_[m]["pseudo"] += shared_t[e]

        # --- 5. level 1: quality of the pseudo-labels (every step) ------------------------------------------
        for m, ch in chains.items():
            if m in ("none",):
                continue
            pseudo_label_quality(rec, m, ch.P, ch.sel, unl, y, st.C, ch.tau)
        ens = chains.get("ensemble")
        if ens is not None and ens.Pe:
            rec["ensemble_weights"] = {e: round(float(w), 4) for e, w in zip(ens.experts, ens.combiner.w)}
            for e, Pe in ens.Pe.items():                           # each expert inside the ensemble
                conf, pred = Pe.max(1)
                s_ = unl & (conf >= ens.tau)
                rec[f"inens_{e}_acc"] = (pred[unl] == y[unl]).float().mean().item() if unl.any() else None
                rec[f"inens_{e}_cov"] = s_.float().sum().item() / max(int(unl.sum()), 1)
                rec[f"inens_{e}_prec"] = (pred[s_] == y[s_]).float().mean().item() if s_.any() else None

        # --- 6. every chain's evolving condensed graph; cond_gcn experts trained for the next step -----------
        for m, ch in chains.items():
            ch.cg, budget, tcl = condense_chain(ch, st, t, gv, H, agg, labeled, a, device)
            rec[f"time_{m}_cluster"] = tcl
            rec[f"time_{m}_condense"] = rec["time_aggregate"] + tcl
            rec[f"{m}_n_syn"] = int(ch.cg.feat.shape[0])
            if ch.cond_model is not None:
                t0 = synced_clock(device)
                ch.cond_model.fit(ch.cg)
                T_[m]["condfit"] = synced_clock(device) - t0
            rec["budget"] = budget
        for m in a.methods:
            rec[f"time_{m}_pseudo"], rec[f"time_{m}_condfit"] = T_[m]["pseudo"], T_[m]["condfit"]
        if "oracle" in chains and "ensemble" in chains:
            rec["time_oracle_pseudo"] = rec["time_ensemble_pseudo"]   # the oracle needs the ensemble's selection

        # --- 7. level 2: GCNs on every G~_t and on G_t (every eval_every steps) -----------------------------
        if t % a.eval_every == 0 or t == a.T:
            arrived = torch.arange(n_t, device=device)
            used_for_selection = st.is_valid_dev[:n_t] if a.select == "valid" else torch.zeros_like(unl)
            main = unl & ~used_for_selection
            any_pl = torch.zeros_like(unl)
            for m, ch in chains.items():
                any_pl |= ch.sel
            base = dict(unlab=arrived[main], unlab_train=arrived[unl & st.is_train_dev[:n_t]],
                        valid=arrived[st.is_valid_dev[:n_t]], test=arrived[st.is_test_dev[:n_t]],
                        shared=arrived[main & ~any_pl],
                        shared_ens=arrived[main & ~chains["ensemble"].sel] if "ensemble" in chains else arrived[main])
            rec.update({f"n_{g}": int(idx.numel()) for g, idx in base.items()})
            full_probs = {}
            for m in WITH_FULL_GCN:
                if m not in chains:
                    continue
                if m == "none":
                    prob, pred, tf, tp = teacher or train_full(st, gv, H, lab_idx, None, select, seed, a, device)
                else:
                    prob, pred, tf, tp = train_full(st, gv, H, lab_idx, chains[m], select, seed, a, device)
                groups = dict(base, pl=arrived[main & chains[m].sel], nopl=arrived[main & ~chains[m].sel])
                score_into(rec, f"{m}_full", prob, pred, y, groups, st.C)
                full_probs[m] = prob
                rec.update({f"time_{m}_full_train": tf["train"], f"time_{m}_full_select": tf["select"],
                            f"time_{m}_full_predict": tp,
                            f"time_{m}_full_total": rec[f"time_{m}_pseudo"] + tf["train"] + tp})
            for m, ch in chains.items():
                groups = dict(base, pl=arrived[main & ch.sel], nopl=arrived[main & ~ch.sel])
                rec[f"n_{m}_pl_main"] = int(groups["pl"].numel())
                evaluate_chain(rec, m, ch, st, gv, H, groups, select, lab_idx, y, seed, a, device, full_probs.get(m))
                rec[f"time_{m}_cond_total"] = (rec[f"time_{m}_pseudo"] + rec[f"time_{m}_condfit"]
                                               + rec[f"time_{m}_condense"] + rec[f"time_{m}_cond_train"]
                                               + rec[f"time_{m}_cond_predict"])
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        save_checkpoint(paths["state"], t, chains, labeled_np, reveal_rng)
        log.info(step_line(rec, a.methods))

    rows = read_steps(paths["steps"])
    json.dump(summarise(rows, name, seed, a.methods, (time.time() - t_run) / 60), open(paths["summary"], "w"),
              indent=1)
    open(paths["done"], "w").close()
    write_summary_csv(a.results)
    log.info(f"[done] {name} -> {paths['summary']}")


# =============================================================================
# 7. SUMMARY AND MAIN
# =============================================================================
def summarise(rows, run, seed, methods, minutes):
    ev = [r for r in rows if "n_shared" in r]
    mean = lambda rs, k: (float(np.mean([r[k] for r in rs if r.get(k) is not None]))
                          if any(r.get(k) is not None for r in rs) else None)
    keys_ev, keys_all = [], []
    for m in methods:
        keys_ev += [f"{m}_cond_{g}_acc" for g in ("unlab", "shared", "shared_ens", "pl", "nopl", "test")]
        keys_ev += [f"{m}_cond_unlab_macro_f1", f"time_{m}_cond_total"]
        if m in WITH_FULL_GCN:
            keys_ev += [f"{m}_full_{g}_acc" for g in ("unlab", "shared", "shared_ens", "test")] + [f"time_{m}_full_total"]
        keys_all += [f"{m}_pl_n", f"{m}_pl_cov", f"{m}_pl_prec", f"{m}_pl_acc", f"{m}_pl_ece", f"time_{m}_pseudo",
                     f"time_{m}_condense"]
    return dict(run=run, dataset=DATASET, seed=seed, methods=methods, steps=len(rows), evaluated_steps=len(ev),
                minutes=round(minutes, 2), script_version=SCRIPT_VERSION, final=rows[-1],
                mean_over_evaluated_steps={k: mean(ev, k) for k in keys_ev},
                mean_over_all_steps={k: mean(rows, k) for k in keys_all})


def write_summary_csv(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "summary_*.json"))):
        s = json.load(open(path))
        row = dict(run=s["run"], seed=s["seed"], steps=s["steps"], minutes=s["minutes"])
        for block in ("mean_over_evaluated_steps", "mean_over_all_steps"):
            for k, v in s[block].items():
                row[f"final_{k}"] = s["final"].get(k)
                row[f"mean_{k}"] = v
        rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(results, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    names = [run_name(a, s) for s in a.seeds]
    if a.list:
        for n in names:
            print(f"  {n:70s} {status(a.results, n)}")
        return
    todo = [s for s, n in zip(a.seeds, names) if status(a.results, n) != "DONE"]
    for s, n in zip(a.seeds, names):
        if s not in todo:
            print(f"[skip] {n} (DONE)")
    if not todo:
        write_summary_csv(a.results)
        return
    print(f"[data] loading ogbn-arxiv from {a.data} (OGB downloads it the first time) ...", flush=True)
    raw = B1.load_ogbn_arxiv(a.data)
    for s in todo:
        run(a, s, raw)


if __name__ == "__main__":
    main()
