#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
baseline2_features.py - Baseline 2: FUSE-GENERATED FEATURES in the featureless setting (ogbn-arxiv-real)
=======================================================================================================
Aim (notes, 9 Nov 2026, page B2)
  Show that FUSE-generated features improve the predictions in featureless settings, and that FUSE is faster
  than other feature-generating algorithms.
To do (same page)
  At each time step compare the prediction accuracies of
    * GCN on G~_t with raw features            (reference: what real features would give)
    * GCN on G~_t with FUSE-generated features
    * GCN on G~_t with features from other feature-generating algorithms
    * predictions of a feature-unaware algorithm
  record the time taken in all cases, and (ii) do the same on the original graph G_t.

Feature sources (--features, all by default)
  raw       the 128-d word2vec features of ogbn-arxiv (z-scored)                    -> reference only
  fuse      FUSE (semi-supervised modularity embedding, 150-d), INCREMENTAL: only new papers, their unlabelled
            neighbours and newly labelled papers are re-optimised (IncrementalFuse of stream_egc.py, the one
            used in the 9-setting runs). Uses the revealed labels.
  deepwalk  DeepWalk (Perozzi et al. 2014: random walks + skip-gram with negative sampling, 128-d), with WARM
            START: the embeddings are kept between steps and only walks from the new papers and their
            neighbours are trained on (the streaming variant sketched in the DeepWalk paper). No labels.
  fastrp    FastRP (Chen et al. 2019, github.com/GTmac/FastRP, 128-d): very sparse random projection of the
            powers of the transition matrix, recomputed at every step (it takes well under a second). No labels.
  degree    trivial floor, 4 numbers per paper: log(1+degree), log(1+sum of neighbour degrees),
            log(1+mean neighbour degree), log(n * PageRank). No labels, no learning.
  Every generated feature matrix is z-scored over the papers that have arrived (label-free, uses no future).
Feature-unaware algorithm
  lp        label propagation (Zhou et al. 2004; the lp expert of stream_egc.py: alpha 0.9, 30 iterations)
            on G_t with the revealed labels. Uses no features at all.

For every feature source, at every step
  features  computed / updated for G_t (timed)
  COND      GECC builds the evolving condensed graph G~_t from these features (warm start from G~_{t-1}),
            eval_runs GCNs are trained on G~_t and predict on G_t
  FULL      one GCN trained on G_t with these features (part (ii) of the notes)

Everything else is identical to baseline1.py (its functions are imported; baseline1.py is not changed):
  ogbn-arxiv-real stream (year order, 100 steps), per-year split (60/10/30 inside every (year, class) group) or
  --split ogb, scarce labels (k = 1 per class per step, top-up), no pseudo-labels, best epoch on the arrived
  validation papers, scores on the arrived unlabelled papers whose labels are never used.

Goodness measures (per method and group unlab / unlab_train / valid / test), as in baseline 1
  acc, micro_f1, macro_f1; fid and kl of COND against FULL with the same features (how much condensation
  loses for this feature source); rel_micro_f1 / rel_macro_f1 = 100 * COND / FULL (DyGC's "Fidelity").
Times (seconds, GPU synchronised)
  time_<f>_features   computing / updating the features at this step
  time_<f>_condense   GECC aggregation + clustering
  time_<f>_cond_train / _select / _predict, time_<f>_full_train / _select / _predict
  time_<f>_cond_total = features + condense + train + predict;  time_<f>_full_total = features + train + predict
  (selection is reported separately and never part of the totals);  speedup_<f> = full_total / cond_total
  time_lp             label propagation (it is its own prediction)

Output   <results>/<run>/   run = e.g. ogbn-arxiv-real_features_raw_scarce_k1_peryear_sel-valid_T100_s1
  config_<run>.json, steps_<run>.jsonl (one line per finished step), state_<run>.pt (checkpoint every
  --checkpoint_every steps: G~_t of every source, FUSE and DeepWalk embeddings, revealed labels, random states),
  log_<run>.txt, summary_<run>.json, DONE;   <results>/summary.csv
Resume   run the same command again: finished runs are skipped, an unfinished run continues after its last
         checkpoint (steps after it are run again).

Usage
  python baseline2_features.py                                 # seed 1, all feature sources, every step
  python baseline2_features.py --features fuse,deepwalk,degree  # a subset (raw is the reference)
  python baseline2_features.py --eval_every 5 --select_every 5  # ~4x faster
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
import baseline1 as B1                                              # noqa: E402  (also finds stream_egc.py)
from stream_egc import GCN, GraphView, IncrementalFuse, label_propagation  # noqa: E402
from baseline1 import (classification_scores, condense, fidelity_scores, make_logger, make_selector,  # noqa: E402
                       mean_std, megabytes, predict_timed, read_steps, reveal_scarce, run_files, seed_everything,
                       status, synced_clock, train_gcn_timed)

SCRIPT_VERSION = "2026-11-15a"
DATASET = "ogbn-arxiv-real"
ALL_FEATURES = ["raw", "fuse", "deepwalk", "fastrp", "degree"]
GROUPS = ["unlab", "unlab_train", "valid", "test"]


# =============================================================================
# 1. ARGUMENTS
# =============================================================================
def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default_data = os.path.join(os.path.dirname(HERE), "egc", "data")
    p.add_argument("--data", default=default_data if os.path.isdir(default_data) else os.path.join(HERE, "data"))
    p.add_argument("--results", default=os.path.join(HERE, "results", "baseline2"))
    p.add_argument("--seeds", default="1")
    p.add_argument("--features", default=",".join(ALL_FEATURES), help="comma list of: " + ", ".join(ALL_FEATURES))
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
                   help="train and score the GCNs every k steps (features and G~_t are updated at every step)")
    p.add_argument("--checkpoint_every", type=int, default=5,
                   help="write the checkpoint every k steps (it holds the FUSE and DeepWalk tables, ~300 MB)")
    # --- DeepWalk ---
    p.add_argument("--dw_dim", type=int, default=128)
    p.add_argument("--dw_walks", type=int, default=10, help="walks per source paper (DeepWalk paper: 80)")
    p.add_argument("--dw_walk_len", type=int, default=20, help="walk length (DeepWalk paper: 40)")
    p.add_argument("--dw_window", type=int, default=5, help="skip-gram window (DeepWalk paper: 10)")
    p.add_argument("--dw_neg", type=int, default=5, help="negative samples per pair")
    p.add_argument("--dw_epochs", type=int, default=1, help="passes over the new walks at every step")
    p.add_argument("--dw_epochs_first", type=int, default=5, help="passes at the first step")
    p.add_argument("--dw_lr", type=float, default=0.01, help="SparseAdam learning rate (PyG Node2Vec default)")
    p.add_argument("--dw_batch", type=int, default=65536, help="skip-gram pairs per batch")
    # --- FastRP (settings of the BlogCatalog configuration in github.com/GTmac/FastRP) ---
    p.add_argument("--rp_dim", type=int, default=128)
    p.add_argument("--rp_weights", default="0,0,1,6.67", help="weights of M R, M^2 R, M^3 R, M^4 R")
    p.add_argument("--rp_alpha", type=float, default=-0.64, help="degree^alpha scaling of the projection rows")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    a.seeds = [int(s) for s in str(a.seeds).split(",") if s.strip()]
    a.features = [f.strip() for f in a.features.split(",") if f.strip()]
    bad = [f for f in a.features if f not in ALL_FEATURES]
    if bad:
        p.error(f"unknown feature source(s) {bad}")
    a.device = "cuda:0" if (a.gpu >= 0 and torch.cuda.is_available()) else "cpu"
    return a


# FUSE settings = the defaults of stream_egc.py (the 9-setting runs)
FUSE_ARGS = SimpleNamespace(fuse_dim=150, fuse_eta=0.05, fuse_lam_sup=1.0, fuse_lam_semi=2.0, fuse_mod_w=1.0,
                            fuse_iters_first=60, fuse_iters=20, fuse_iters_labels=10, fuse_walks=10,
                            fuse_walk_len=5, fuse_attn_tau=0.5)

RESUME_KEYS = ["features", "split", "T", "k_labels", "topup", "reduction_rate", "select", "select_every", "epochs",
               "hidden", "lr", "wd", "eval_runs", "eval_every", "dw_dim", "dw_walks", "dw_walk_len", "dw_window",
               "dw_neg", "dw_epochs", "dw_epochs_first", "dw_lr", "dw_batch", "rp_dim", "rp_weights", "rp_alpha"]


def run_name(a, seed):
    tags = "_peryear" if a.split == "per_year" else ""
    tags += "" if a.select == "none" else f"_sel-{a.select}" + ("" if a.select_every == 1 else str(a.select_every))
    feats = "all" if a.features == ALL_FEATURES else "-".join(a.features)
    return f"{DATASET}_features_{feats}_scarce_k{a.k_labels}{tags}_T{a.T}_s{seed}"


# =============================================================================
# 2. FEATURE GENERATORS (featureless: they see only the graph, FUSE also the revealed labels)
# =============================================================================
def zscore(X):
    """column-wise z-score over the rows given (the arrived papers): label-free, no future information."""
    return (X - X.mean(0)) / (X.std(0) + 1e-8)


def random_walks(gv, start, length):
    """uniform random walks on G_t from the papers in `start`; a paper without edges stays where it is.
    Returns [len(start), length] paper ids."""
    rowptr, col = gv.csr
    deg = rowptr[1:] - rowptr[:-1]
    cur, walk = start, [start]
    for _ in range(length - 1):
        d = deg[cur]
        offset = (torch.rand(cur.shape, device=cur.device) * d).long()
        nxt = col[(rowptr[cur] + offset).clamp(max=max(col.numel() - 1, 0))] if col.numel() else cur
        cur = torch.where(d > 0, nxt, cur)
        walk.append(cur)
    return torch.stack(walk, 1)


class IncrementalDeepWalk:
    """DeepWalk with warm start. Two embedding tables (input = the features, output = context vectors) for all
    papers; at every step the walks start from the new papers and from the old papers they cite / are cited by,
    and skip-gram with negative sampling is trained on the (centre, context) pairs inside the window. Papers far
    from the new ones keep their embeddings (like the anchor-frozen FUSE). A new SparseAdam optimiser is made at
    every step, so the checkpoint only needs the two tables."""

    def __init__(self, N, a, device):
        self.a, self.device = a, device
        self.emb_in = torch.nn.Embedding(N, a.dw_dim, sparse=True).to(device)
        self.emb_out = torch.nn.Embedding(N, a.dw_dim, sparse=True).to(device)
        torch.nn.init.uniform_(self.emb_in.weight, -0.5 / a.dw_dim, 0.5 / a.dw_dim)   # word2vec initialisation
        torch.nn.init.zeros_(self.emb_out.weight)

    def update(self, gv, n_prev):
        a, n = self.a, gv.n
        if n_prev == 0:
            sources = torch.arange(n, device=self.device)
            epochs = a.dw_epochs_first
        else:
            new = torch.arange(n_prev, n, device=self.device)
            touched = gv.lo[(gv.hi >= n_prev) & (gv.lo < n_prev)]                     # old papers linked to new
            sources = torch.cat([new, torch.unique(touched)])
            epochs = a.dw_epochs
        noise = (gv.deg[:n] + 1).pow(0.75)                                             # word2vec noise distribution
        opt = torch.optim.SparseAdam(list(self.emb_in.parameters()) + list(self.emb_out.parameters()), lr=a.dw_lr)
        chunk = max(1, 200_000 // a.dw_walk_len)                                     # walks per chunk (memory)
        for _ in range(epochs):
            starts = sources.repeat(a.dw_walks)
            starts = starts[torch.randperm(starts.numel(), device=self.device)]
            for s in range(0, starts.numel(), chunk):
                walks = random_walks(gv, starts[s:s + chunk], a.dw_walk_len)
                centre, context = self._pairs(walks)
                perm = torch.randperm(centre.numel(), device=self.device)
                for b in range(0, perm.numel(), a.dw_batch):
                    idx = perm[b:b + a.dw_batch]
                    self._sgns_step(centre[idx], context[idx], noise, opt)

    def _pairs(self, walks):
        cs, xs = [], []
        for off in range(1, self.a.dw_window + 1):
            if off >= walks.shape[1]:
                break
            u, v = walks[:, :-off].reshape(-1), walks[:, off:].reshape(-1)
            cs += [u, v]
            xs += [v, u]
        centre, context = torch.cat(cs), torch.cat(xs)
        keep = centre != context                                                     # isolated papers: no pairs
        return centre[keep], context[keep]

    def _sgns_step(self, centre, context, noise, opt):
        neg = torch.multinomial(noise, centre.numel() * self.a.dw_neg, replacement=True).view(-1, self.a.dw_neg)
        u = self.emb_in(centre)
        pos = (u * self.emb_out(context)).sum(1)
        negs = torch.bmm(self.emb_out(neg), u.unsqueeze(2)).squeeze(2)
        loss = -(F.logsigmoid(pos).mean() + F.logsigmoid(-negs).sum(1).mean())
        opt.zero_grad()
        loss.backward()
        opt.step()

    def features(self, n):
        return self.emb_in.weight[:n].detach()


class FastRP:
    """FastRP as in fastrp.py of github.com/GTmac/FastRP: transition matrix M = D^-1 A; very sparse random
    projection R (density 1/sqrt(N), entries +-1 before scaling) whose row of paper i is scaled by deg_i^alpha;
    U_1 = M R, U_k = M U_{k-1}; every U_k is L2-normalised row-wise; U = sum_k w_k U_k; finally every column is
    standardised. R is drawn ONCE for all papers (seeded), so a paper keeps its projection row across steps."""

    def __init__(self, N, a, device, seed):
        g = torch.Generator().manual_seed(seed + 23)
        density = 1.0 / math.sqrt(N)
        mask = torch.rand(N, a.rp_dim, generator=g) < density
        sign = torch.where(torch.rand(N, a.rp_dim, generator=g) < 0.5, -1.0, 1.0)
        self.R = (mask * sign).to(device)                                            # [N, d]
        self.weights = [float(w) for w in a.rp_weights.split(",")]
        self.alpha = a.rp_alpha

    def features(self, gv):
        n = gv.n
        deg = gv.deg[:n]
        R = self.R[:n] * deg.clamp_min(1).pow(self.alpha)[:, None]
        inv_deg = torch.where(deg > 0, 1.0 / deg.clamp_min(1), torch.zeros_like(deg))[:, None]
        U, out = R, torch.zeros_like(R)
        for w in self.weights:
            U = inv_deg * gv.spmm_raw(U)                                              # M @ U  (M = D^-1 A)
            if w != 0:
                out += w * F.normalize(U, dim=1)
        return zscore(out)


def degree_features(gv, pagerank_iters=20, damping=0.85):
    """the trivial floor: 4 structural numbers per paper, from G_t only."""
    n, deg = gv.n, gv.deg[:gv.n]
    ones = torch.ones(n, 1, device=deg.device)
    nbr_deg_sum = gv.spmm_raw(deg[:, None]).squeeze(1)
    nbr_deg_mean = nbr_deg_sum / deg.clamp_min(1)
    pr = torch.full((n, 1), 1.0 / n, device=deg.device)
    inv_deg = torch.where(deg > 0, 1.0 / deg.clamp_min(1), torch.zeros_like(deg))[:, None]
    for _ in range(pagerank_iters):                                                    # power iteration
        dangling = pr[deg == 0].sum()
        pr = damping * (gv.spmm_raw(pr * inv_deg) + dangling / n) + (1 - damping) / n * ones
    X = torch.stack([torch.log1p(deg), torch.log1p(nbr_deg_sum), torch.log1p(nbr_deg_mean),
                     torch.log(n * pr.squeeze(1) + 1e-12)], 1)
    return zscore(X)


# =============================================================================
# 3. ONE TIME STEP
# =============================================================================
def score_into(rec, name, prob, pred, y, groups, C, prob_ref=None):
    for g, idx in groups.items():
        for k, v in classification_scores(pred[idx], y[idx], C).items():
            rec[f"{name}_{g}_{k}"] = v
        if prob_ref is not None and g in ("unlab", "test"):
            for k, v in fidelity_scores(prob[idx], prob_ref[idx]).items():
                rec[f"{name}_{g}_{k}"] = v


def evaluate_source(rec, f, H, cg, st, gv, groups, select, lab_idx, y, seed, a, device):
    """FULL GCN on G_t and eval_runs GCNs on G~_t, both with the features H of source f."""
    seed_everything(seed + 200)
    full = GCN(H.shape[1], a.hidden, st.C, dropout=0.5).to(device)
    tf = train_gcn_timed(full, H, gv.A_hat, y[lab_idx], lab_idx, a, device, select)
    prob_full, pred_full, tp = predict_timed(full, H, gv.A_hat, device)
    score_into(rec, f"{f}_full", prob_full, pred_full, y, groups, st.C)
    rec.update({f"time_{f}_full_train": tf["train"], f"time_{f}_full_select": tf["select"],
                f"time_{f}_full_predict": tp})
    runs, times = [], []
    for r in range(a.eval_runs):
        seed_everything(seed + 100 + r)
        model = GCN(H.shape[1], a.hidden, st.C).to(device)
        tc = train_gcn_timed(model, cg.feat, cg.adj, cg.labels, None, a, device, select)
        prob, pred, tpc = predict_timed(model, H, gv.A_hat, device)
        one = {}
        score_into(one, f"{f}_cond", prob, pred, y, groups, st.C, prob_full)
        runs.append(one)
        times.append((tc["train"], tc["select"], tpc))
    for k in runs[0]:
        rec[k], sd = mean_std([r_[k] for r_ in runs])
        if k.endswith(("_acc", "_macro_f1", "_micro_f1")):
            rec[k + "_std"] = sd
    for i, part in enumerate(("train", "select", "predict")):
        rec[f"time_{f}_cond_{part}"] = float(np.mean([t[i] for t in times]))
    for m in ("micro_f1", "macro_f1"):
        c, fu = rec.get(f"{f}_cond_unlab_{m}"), rec.get(f"{f}_full_unlab_{m}")
        if c is not None and fu:
            rec[f"{f}_rel_{m}"] = 100 * c / fu


def step_line(r, feats):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = f"[t={r['t']:03d}] n={r['n']:,} lab={r['n_lab']:,}"
    if "n_unlab" in r:
        s += f" | unlab({r['n_unlab']:,}) acc G~/G:"
        s += "".join(f" {f} {pc(r.get(f'{f}_cond_unlab_acc'))}/{pc(r.get(f'{f}_full_unlab_acc'))}" for f in feats)
        s += f" lp {pc(r.get('lp_unlab_acc'))}"
    s += " | feature s:" + "".join(f" {f} {r[f'time_{f}_features']:.2f}" for f in feats if f != "raw")
    return s


# =============================================================================
# 4. CHECKPOINT
# =============================================================================
def save_checkpoint(path, t, conds, labeled_np, reveal_rng, fuse, dw):
    state = dict(t=t, script_version=SCRIPT_VERSION, labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(),
                 conds={f: dict(feat=c.feat.cpu(), labels=c.labels.cpu(), mass=c.mass.cpu()) for f, c in conds.items()},
                 fuse_S=None if fuse is None or fuse.S is None else fuse.S.cpu(),
                 dw=None if dw is None else dict(emb_in=dw.emb_in.weight.detach().cpu(),
                                                 emb_out=dw.emb_out.weight.detach().cpu()),
                 rng=dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                          cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None))
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device, reveal_rng, fuse, dw):
    s = torch.load(path, map_location="cpu", weights_only=False)
    random.setstate(s["rng"]["python"])
    np.random.set_state(s["rng"]["numpy"])
    torch.set_rng_state(s["rng"]["torch"])
    if s["rng"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["rng"]["cuda"])
    reveal_rng.set_state(s["reveal_rng"])
    conds = {f: B1.CondensedGraph(c["feat"].to(device), c["labels"].to(device), c["mass"].to(device))
             for f, c in s["conds"].items()}
    if fuse is not None and s["fuse_S"] is not None:
        fuse.S = s["fuse_S"].to(device)
    if dw is not None and s["dw"] is not None:
        with torch.no_grad():
            dw.emb_in.weight.copy_(s["dw"]["emb_in"].to(device))
            dw.emb_out.weight.copy_(s["dw"]["emb_out"].to(device))
    return s["t"], conds, s["labeled"]


# =============================================================================
# 5. ONE RUN (one seed)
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

    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  features {a.features}")
    seed_everything(seed)
    st = B1.build_stream(raw, a.T, seed, log, a.split)
    st.y_dev = torch.from_numpy(st.y).to(device)
    st.is_train_dev, st.is_valid_dev, st.is_test_dev = (torch.from_numpy(m).to(device)
                                                        for m in (st.is_train, st.is_valid, st.is_test))
    x_dev, e_lo, e_hi = st.x.to(device), st.e_lo.to(device), st.e_hi.to(device)
    json.dump(dict(args={k: v for k, v in vars(a).items() if k != "seeds"}, seed=seed, data=st.stats,
                   fuse=vars(FUSE_ARGS), script_version=SCRIPT_VERSION), open(paths["config"], "w"), indent=1)

    # --- the feature generators ---------------------------------------------------------------------------
    fuse = IncrementalFuse(FUSE_ARGS.fuse_dim, st.C, FUSE_ARGS, device) if "fuse" in a.features else None
    dw = IncrementalDeepWalk(st.N, a, device) if "deepwalk" in a.features else None
    rp = FastRP(st.N, a, device, seed) if "fastrp" in a.features else None
    seed_everything(seed)

    # --- start or resume ----------------------------------------------------------------------------------
    reveal_rng = np.random.RandomState(seed + 1)
    start, conds, labeled_np = 1, {}, np.zeros(st.N, bool)
    if os.path.exists(paths["state"]):
        last_t, conds, labeled_np = load_checkpoint(paths["state"], device, reveal_rng, fuse, dw)
        done = read_steps(paths["steps"], last_t)
        start = last_t + 1
        log.info(f"[resume] {len(done)} steps already done -> continuing at step {start}")
    else:
        read_steps(paths["steps"], 0)
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    for t in range(start, a.T + 1):
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        gv = GraphView(e_lo[:m_t], e_hi[:m_t], n_t)
        rec = dict(t=t, n=n_t, m=m_t, new_papers=n_t - n_prev, years=[int(st.year[n_prev]), int(st.year[n_t - 1])])
        feats, ftime = {}, {}

        # FUSE, part 1: new papers arrive (labels revealed up to t-1), as in stream_egc.py
        if fuse is not None:
            t0 = synced_clock(device)
            lab_idx = labeled[:n_t].nonzero().squeeze(1)
            fuse.on_arrival(gv, n_prev, lab_idx, st.y_dev[lab_idx])
            ftime["fuse"] = synced_clock(device) - t0

        # labels revealed at this step
        new_lab = reveal_scarce(st, labeled_np, n_prev, n_t, a.k_labels, a.topup, reveal_rng)
        labeled_np[new_lab] = True
        new_lab_t = torch.from_numpy(new_lab).to(device)
        labeled[new_lab_t] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(len(new_lab)))

        # features of every source for G_t (timed)
        for f in a.features:
            t0 = synced_clock(device)
            if f == "raw":
                X = x_dev[:n_t]
            elif f == "fuse":
                fuse.on_labels(gv, new_lab_t, lab_idx, st.y_dev[lab_idx])        # FUSE, part 2: new labels
                X = zscore(fuse.S[:n_t])
            elif f == "deepwalk":
                dw.update(gv, n_prev)
                X = zscore(dw.features(n_t))
            elif f == "fastrp":
                X = rp.features(gv)
            else:
                X = degree_features(gv)
            feats[f] = X
            ftime[f] = ftime.get(f, 0.0) + synced_clock(device) - t0
            rec[f"time_{f}_features"] = ftime[f]

        # evolving condensed graph of every source (GECC, warm start)
        for f, X in feats.items():
            conds[f], budget, tc = condense(st, t, gv, X, labeled, conds.get(f), a, device)
            rec.update({f"time_{f}_condense": tc["condense"], f"{f}_n_syn": int(conds[f].feat.shape[0]),
                        f"storage_{f}_cond_mb": megabytes(conds[f].feat, conds[f].labels)})
            rec["budget"] = budget
        rec["storage_full_mb"] = megabytes(x_dev[:n_t], gv.lo, gv.hi)

        # train and score
        if t % a.eval_every == 0 or t == a.T:
            y = st.y_dev[:n_t]
            arrived = torch.arange(n_t, device=device)
            unlab = ~labeled[:n_t]
            used_for_selection = st.is_valid_dev[:n_t] if a.select == "valid" else torch.zeros_like(unlab)
            groups = dict(unlab=arrived[unlab & ~used_for_selection],
                          unlab_train=arrived[unlab & st.is_train_dev[:n_t]],
                          valid=arrived[st.is_valid_dev[:n_t]],
                          test=arrived[st.is_test_dev[:n_t]])
            rec.update({f"n_{g}": int(idx.numel()) for g, idx in groups.items()})
            for f, X in feats.items():
                select = make_selector(a, X, gv.A_hat, y, groups["valid"])
                evaluate_source(rec, f, X, conds[f], st, gv, groups, select, lab_idx, y, seed, a, device)
                rec[f"time_{f}_cond_total"] = (rec[f"time_{f}_features"] + rec[f"time_{f}_condense"]
                                               + rec[f"time_{f}_cond_train"] + rec[f"time_{f}_cond_predict"])
                rec[f"time_{f}_full_total"] = (rec[f"time_{f}_features"] + rec[f"time_{f}_full_train"]
                                               + rec[f"time_{f}_full_predict"])
                rec[f"speedup_{f}"] = rec[f"time_{f}_full_total"] / max(rec[f"time_{f}_cond_total"], 1e-9)
            # feature-unaware: label propagation on G_t with the revealed labels
            t0 = synced_clock(device)
            P = label_propagation(gv.A_hat, lab_idx, y[lab_idx], st.C, 0.9, 30, 0.05)
            pred = P.argmax(1)
            rec["time_lp"] = synced_clock(device) - t0
            score_into(rec, "lp", P, pred, y, groups, st.C)
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if t % a.checkpoint_every == 0 or t == a.T:
            save_checkpoint(paths["state"], t, conds, labeled_np, reveal_rng, fuse, dw)
        log.info(step_line(rec, a.features))

    rows = read_steps(paths["steps"])
    json.dump(summarise(rows, name, seed, a.features, (time.time() - t_run) / 60), open(paths["summary"], "w"),
              indent=1)
    open(paths["done"], "w").close()
    write_summary_csv(a.results)
    log.info(f"[done] {name} -> {paths['summary']}")


# =============================================================================
# 6. SUMMARY
# =============================================================================
def summarise(rows, run, seed, feats, minutes):
    ev = [r for r in rows if "lp_unlab_acc" in r]
    mean = lambda k: (float(np.mean([r[k] for r in ev if r.get(k) is not None]))
                      if any(r.get(k) is not None for r in ev) else None)
    keys = ["lp_unlab_acc", "lp_unlab_macro_f1", "lp_test_acc", "time_lp"]
    for f in feats:
        keys += [f"{f}_{m}_unlab_{s}" for m in ("cond", "full") for s in ("acc", "macro_f1")]
        keys += [f"{f}_cond_unlab_fid", f"{f}_cond_test_acc", f"{f}_full_test_acc", f"speedup_{f}",
                 f"time_{f}_features", f"time_{f}_condense", f"time_{f}_cond_total", f"time_{f}_full_total"]
    return dict(run=run, dataset=DATASET, seed=seed, features=feats, steps=len(rows), evaluated_steps=len(ev),
                minutes=round(minutes, 2), script_version=SCRIPT_VERSION, final=rows[-1],
                mean_over_evaluated_steps={k: mean(k) for k in keys})


def write_summary_csv(results):
    rows = []
    for path in sorted(glob.glob(os.path.join(results, "*", "summary_*.json"))):
        s = json.load(open(path))
        row = dict(run=s["run"], seed=s["seed"], steps=s["steps"], minutes=s["minutes"])
        for k, v in s["mean_over_evaluated_steps"].items():
            row[f"final_{k}"] = s["final"].get(k)
            row[f"mean_{k}"] = v
        rows.append(row)
    if rows:
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(results, "summary.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)


# =============================================================================
# 7. MAIN
# =============================================================================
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
