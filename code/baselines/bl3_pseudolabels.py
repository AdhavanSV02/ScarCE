#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bl3_pseudolabels.py - Baseline 3 on several datasets: do the PSEUDO-LABELS of the expert ensemble help?
=======================================================================================================
Multi-dataset version of baseline3_pseudolabels.py (same baseline and measures; that file is unchanged).
Datasets: ogbn-arxiv-real, ogbn-products, reddit, tmall (--datasets a,b,c); stream, split, labels, context nodes,
GECC and warm-up tuning from bl_common.py (shared with baselines 1 and 2).

Chains (each with its own evolving condensed graph): none, ensemble, each expert alone (lp, ls, cond_gcn, cond_proto;
dropped by --light), self_training (GCN teacher on G_t, as many pseudo-labels as the ensemble by default), oracle
(the ensemble's nodes with their true labels). Experts of the ensemble: the dataset's default (bl_common.DATASETS;
ogbn-products has no 'ls', whose exact kNN is impossible at 2.4 M nodes) or --experts. Context nodes are never
pseudo-labelled or scored.
Input features: raw if the dataset has them, else FUSE (--features auto | raw | fuse).
Level 1 (every step): pseudo-label quality (n, coverage, precision, accuracy, macro-F1, calibration, tau; every expert
inside the ensemble; hedge weights).  Level 2 (every eval_every steps): GCNs on every chain's G~_t, and full-graph
GCNs for none / ensemble / self_training / oracle; groups unlab (MAIN), unlab_train, valid, test, pl / nopl (the
method's own pseudo-labelled / other nodes), shared (no method pseudo-labelled), shared_ens (not pseudo-labelled by the
ensemble).  Times as in baseline3_pseudolabels.py, plus time_tuning (one tuning for the run, on the input features,
charged to every chain in the cumulative times).
Output   <results>/<run>/  run = <dataset>_bl3_<full|light>_<features>_scarce_k<k>_<split>_sel-valid_T<T>_s<seed>
Usage    python bl3_pseudolabels.py --datasets ogbn-arxiv-real,reddit,tmall --seeds 1 [--light]
"""

import argparse
import glob
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_common as C                                                          # noqa: E402
from stream_egc import (CondExpert, Combiner, ExpertBuffer, KNNCache, label_propagation, laplacian_shot,  # noqa: E402
                        proto_expert)

SCRIPT_VERSION = "2026-11-27a"   # budget in the run name (non-default budgets)   # b: --no_full, --chains, per-step memory release
WITH_FULL_GCN = ["none", "ensemble", "self_training", "oracle"]
EXPERT_ARGS = SimpleNamespace(lp_alpha=0.9, lp_iters=30, lp_eps=0.05, ls_knn=10, ls_lambda=2.0, ls_tau=0.1,
                              ls_iters=20, proto_tau=0.5, combiner="hedge", fixed_w=None, hedge_beta=5.0, share=0.05,
                              stack_l2=0.1, buffer_decay=0.97, thr_target=0.8, thr_min=0.5, thr_max=0.95,
                              thr_init=0.7, cond_epochs=200, cond_epochs_warm=100, hidden=128, lr=0.01, wd=5e-4,
                              mass_weighted=True, w_lab=3.0)
RESUME_KEYS = ["split", "T", "k_labels", "topup", "reduction_rate", "warmup_frac", "tune", "tune_runs",
               "tune_select_every", "select", "select_every", "epochs", "hidden", "lr", "wd", "eval_runs", "eval_every",
               "light", "st_per_class", "experts", "input_source", "no_full", "chains"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p, "bl3")
    p.add_argument("--features", choices=["auto", "raw", "fuse"], default="auto")
    p.add_argument("--light", action="store_true", help="only none, ensemble, self_training, oracle")
    p.add_argument("--experts", default=None, help="experts of the ensemble (default: the dataset's)")
    p.add_argument("--st_per_class", type=int, default=0, help="self-training per class; 0 = as many as the ensemble")
    p.add_argument("--no_full", action="store_true",
                   help="no GCN on the full graph G_t: drops the full-graph scores and self-training (its teacher is a\n"
                        "full-graph GCN); for graphs too large to retrain on every evaluated step (ogbn-products)")
    p.add_argument("--chains", default=None,
                   help="run only these chains (comma list, e.g. none,ensemble,oracle or lp,cond_gcn,cond_proto); the\n"
                        "chains are independent (oracle needs ensemble), so a big graph can be split over several runs")
    return C.finalize_args(p.parse_args(argv))


def run_name(d, seed):
    sel = "" if d.select == "none" else f"_sel-{d.select}" + ("" if d.select_every == 1 else str(d.select_every))
    st_ = "" if d.st_per_class == 0 else f"_st{d.st_per_class}"
    ex = "" if d.experts == C.DATASETS[d.dataset]["experts"] else "_exp-" + d.experts.replace(",", "-")
    ex += "" if not d.chains else "_ch-" + d.chains.replace(",", "-")
    ex += "_nofull" if d.no_full else ""
    return (f"{d.dataset}_bl3_{'light' if d.light else 'full'}_{d.input_source}_scarce_k{d.k_labels}{C.budget_tag(d)}_{d.split}{sel}"
            f"{st_}{ex}_T{d.T}_s{seed}")


# =============================================================================
# CHAINS
# =============================================================================
class Chain:
    def __init__(self, name, experts, n_classes, device):
        self.name = name
        self.experts = experts if name == "ensemble" else ([name] if name in experts else [])
        self.cg = None
        self.cond_model = CondExpert(EXPERT_ARGS, n_classes, device) if "cond_gcn" in self.experts else None
        self.combiner = Combiner(self.experts, EXPERT_ARGS, device) if self.experts else None
        self.buffer = ExpertBuffer() if self.experts else None
        self.P = self.tau = self.sel = self.elig = self.Pe = None

    def state(self):
        s = dict(cg=C.cg_state(self.cg))
        if self.cond_model is not None and self.cond_model.model is not None:
            s["cond_model"] = dict(d=self.cond_model.model.d,
                                   weights={k: v.cpu() for k, v in self.cond_model.model.state_dict().items()})
        if self.combiner is not None:
            s["combiner"] = dict(w=self.combiner.w.cpu(), logT=self.combiner.logT)
            s["buffer"] = dict(P=[p.cpu() for p in self.buffer.P], y=[v.cpu() for v in self.buffer.y],
                               t=[v.cpu() for v in self.buffer.t])
        return s

    def load(self, s, n_classes, device):
        self.cg = C.cg_load(s["cg"], device)
        if "cond_model" in s:
            self.cond_model.model = C.GCN(s["cond_model"]["d"], EXPERT_ARGS.hidden, n_classes).to(device)
            self.cond_model.model.load_state_dict(s["cond_model"]["weights"])
        if "combiner" in s:
            self.combiner.w, self.combiner.logT = s["combiner"]["w"].to(device), s["combiner"]["logT"]
            self.buffer.P = [p.to(device) for p in s["buffer"]["P"]]
            self.buffer.y = [v.to(device) for v in s["buffer"]["y"]]
            self.buffer.t = [v.to(device) for v in s["buffer"]["t"]]


def chain_expert_probs(ch, shared, H, agg_for_proto, gv, n_classes, device, times):
    out = {e: shared[e] for e in ch.experts if e in shared}
    if ch.cg is not None:
        if "cond_gcn" in ch.experts:
            t0 = C.synced_clock(device)
            out["cond_gcn"] = ch.cond_model.predict(H, gv.A_hat)
            times["pseudo"] += C.synced_clock(device) - t0
        if "cond_proto" in ch.experts:
            t0 = C.synced_clock(device)
            out["cond_proto"] = proto_expert(agg_for_proto, ch.cg, n_classes, EXPERT_ARGS.proto_tau)
            times["pseudo"] += C.synced_clock(device) - t0
    return out


def shared_experts(names, agg, gv, lab_idx, lab_y, n_classes, knn, t, device, times):
    out = {}
    if lab_idx.numel() == 0:
        return out
    if "lp" in names:
        t0 = C.synced_clock(device)
        out["lp"] = label_propagation(gv.A_hat, lab_idx, lab_y, n_classes, EXPERT_ARGS.lp_alpha, EXPERT_ARGS.lp_iters,
                                      EXPERT_ARGS.lp_eps)
        times["lp"] += C.synced_clock(device) - t0
    if "ls" in names:
        t0 = C.synced_clock(device)
        ki, kw = knn.get(agg, t, EXPERT_ARGS.ls_knn)
        out["ls"] = laplacian_shot(agg, lab_idx, lab_y, n_classes, ki, kw, EXPERT_ARGS.ls_lambda, EXPERT_ARGS.ls_tau,
                                   EXPERT_ARGS.ls_iters)
        times["ls"] += C.synced_clock(device) - t0
    return out


def ece(prob, true, bins=15):
    conf, pred = prob.max(1)
    ok = (pred == true).float()
    b = (conf * bins).long().clamp(max=bins - 1)
    return float(sum((b == i).float().mean() * (ok[b == i].mean() - conf[b == i].mean()).abs()
                     for i in range(bins) if (b == i).any()))


def pseudo_label_quality(rec, name, P, sel, unl, y, n_classes, tau):
    rec[f"{name}_pl_n"] = int(sel.sum())
    rec[f"{name}_pl_tau"] = None if tau is None or tau > 1 else float(tau)
    if P is None or not unl.any():
        return
    conf, pred = P.max(1)
    rec[f"{name}_pl_cov"] = sel.float().sum().item() / max(int(unl.sum()), 1)
    rec[f"{name}_pl_prec"] = (pred[sel] == y[sel]).float().mean().item() if sel.any() else None
    s = C.classification_scores(pred[unl], y[unl], n_classes)
    rec[f"{name}_pl_acc"], rec[f"{name}_pl_macro_f1"] = s["acc"], s["macro_f1"]
    rec[f"{name}_pl_ece"] = ece(P[unl], y[unl])


def make_pseudo_labels(chains, st, gv, H, agg_proto, labeled, lab_idx, unl, shared2, teacher_prob, d, device, T_):
    n_t, ncls = gv.n, st.C
    uniform = torch.full((n_t, ncls), 1.0 / ncls, device=device)
    onehot = F.one_hot(st.y_dev[lab_idx], ncls).float()
    everyone = torch.ones(n_t, dtype=torch.bool, device=device)
    for name, ch in chains.items():
        if not ch.experts:
            continue
        Pe2 = chain_expert_probs(ch, shared2, H, agg_proto, gv, ncls, device, T_[name])
        t0 = C.synced_clock(device)
        if Pe2:
            P = ch.combiner.mix(Pe2)
            tau = ch.combiner.threshold(ch.buffer, st.cur_t)
        else:
            P, tau = uniform.clone(), 2.0
        P[lab_idx] = onehot
        ch.P, ch.tau, ch.elig, ch.Pe = P, tau, everyone, Pe2
        ch.sel = unl & (P.max(1).values >= tau)
        T_[name]["pseudo"] += C.synced_clock(device) - t0
    if "none" in chains:
        P = uniform.clone()
        P[lab_idx] = onehot
        chains["none"].P, chains["none"].tau, chains["none"].elig = P, 2.0, everyone
        chains["none"].sel = torch.zeros(n_t, dtype=torch.bool, device=device)
    ens = chains.get("ensemble")
    if "oracle" in chains:
        P = ens.P.clone()
        P[ens.sel] = F.one_hot(st.y_dev[:n_t][ens.sel], ncls).float()
        o = chains["oracle"]
        o.P, o.tau, o.elig, o.sel = P, ens.tau, everyone, ens.sel.clone()
    if "self_training" not in chains:
        return
    t0 = C.synced_clock(device)
    conf, pred = teacher_prob.max(1)
    n_wanted = d.st_per_class if d.st_per_class > 0 else math.ceil(int(ens.sel.sum()) / ncls)
    sel = torch.zeros(n_t, dtype=torch.bool, device=device)
    if n_wanted > 0:
        for c in range(ncls):
            cand = (unl & (pred == c)).nonzero().squeeze(1)
            if cand.numel():
                sel[cand[conf[cand].topk(min(n_wanted, cand.numel())).indices]] = True
    P = teacher_prob.clone()
    P[lab_idx] = onehot
    s_ = chains["self_training"]
    s_.P, s_.tau, s_.sel, s_.elig = P, 0.0, sel, sel | labeled[:n_t]
    T_["self_training"]["pseudo"] += C.synced_clock(device) - t0


def step_line(r, methods):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = f"[t={r['t']:03d}{'w' if r['warmup'] else ' '}] n={r['n']:,} lab={r['n_lab']:,} | pseudo n/prec:"
    s += "".join(f" {m} {r.get(f'{m}_pl_n', 0)}/{pc(r.get(f'{m}_pl_prec'))}" for m in methods
                 if m not in ("none", "oracle"))
    if r.get("evaluated"):
        sh = "shared" if r["n_shared"] >= 100 or "n_shared_ens" not in r else "shared_ens"
        s += f" | G~ acc unlab({r['n_unlab']:,})/{sh}({r['n_' + sh]:,}):"
        s += "".join(f" {m} {pc(r.get(f'{m}_cond_unlab_acc'))}/{pc(r.get(f'{m}_cond_{sh}_acc'))}" for m in methods)
    return s


# =============================================================================
# ONE RUN
# =============================================================================
def run(a, name_ds, seed, raw):
    d = C.dataset_args(a, name_ds)
    d.experts = a.experts or C.DATASETS[name_ds]["experts"]
    experts = [e.strip() for e in d.experts.split(",") if e.strip()]
    methods = ["none", "ensemble"] + ([] if d.light else experts) + ["self_training", "oracle"]
    if d.no_full:                                              # self-training's teacher is a full-graph GCN
        methods.remove("self_training")
    if d.chains:
        want = [m.strip() for m in d.chains.split(",") if m.strip()]
        bad = [m for m in want if m not in methods]
        if bad:
            sys.exit(f"--chains {bad} not available here; possible: {methods}")
        if any(m in want for m in ("oracle", "self_training")) and "ensemble" not in want:
            sys.exit("--chains: oracle and self_training need the ensemble chain in the same run")
        methods = [m for m in methods if m in want]
    full_methods = [] if d.no_full else [m for m in WITH_FULL_GCN if m in methods]
    device = torch.device(d.device)
    log0 = []
    st = C.build_stream(raw, d, seed, log0.append)
    d.input_source = C.input_source_name(st, a.features)
    name = run_name(d, seed)
    out = os.path.join(d.results, name)
    os.makedirs(out, exist_ok=True)
    paths = C.run_files(out, name)
    if C.status(d.results, name) == "DONE":
        print(f"[skip] {name} (DONE)")
        return
    log = C.make_logger(paths["log"])
    C.check_config(paths, d, RESUME_KEYS, log)
    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  methods {methods}  features {d.input_source}"
             f"  warm-up 1..{d.t_warmup}")
    for m in log0:
        log.info(m)
    C.to_device(st, device)
    C.GPU_CSR["on"] = bool(d.no_full)
    C.write_config(paths, d, st, dict(script_version=SCRIPT_VERSION, methods=methods, experts_args=vars(EXPERT_ARGS)))

    C.seed_everything(seed)
    source = C.SOURCES[d.input_source](st, d, device, seed)
    chains = {m: Chain(m, experts, st.C, device) for m in methods}
    knn = KNNCache()
    reveal_rng = np.random.RandomState(seed + 1)
    start, labeled_np, tuned = 1, np.zeros(st.N, bool), None
    if os.path.exists(paths["state"]):
        s = torch.load(paths["state"], map_location="cpu", weights_only=False)
        C.set_rng_state(s["rng"])
        reveal_rng.set_state(s["reveal_rng"])
        labeled_np, tuned = s["labeled"], s["tuned"]
        for m, ch in chains.items():
            ch.load(s["chains"][m], st.C, device)
        source.load(s["source"])
        start = s["t"] + 1
        log.info(f"[resume] {len(C.read_steps(paths['steps'], s['t']))} steps done -> continuing at step {start}")
    else:
        C.read_steps(paths["steps"], 0)
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    gv = H = H1 = agg = agg_proto = agg1 = agg1_proto = Pe1 = shared1 = shared2 = teacher = select = None
    full_probs = probs = None
    for t in range(start, d.T + 1):
        gv = H = H1 = agg = agg_proto = agg1 = agg1_proto = Pe1 = shared1 = shared2 = teacher = select = None
        full_probs = probs = None                                 # drop the previous step's tensors first
        for ch in chains.values():
            ch.Pe = None
        C.free_step_memory(device)
        t_step = time.time()
        st.cur_t = t
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t = int(st.n_t[t - 1]), int(st.n_t[t])
        gv = C.graph_at(st, t)
        y = st.y_dev[:n_t]
        T_ = {m: dict(pseudo=0.0, condfit=0.0) for m in methods}
        shared_t = dict(lp=0.0, ls=0.0)
        rec = dict(t=t, n=n_t, m=int(st.m_t[t]), warmup=t <= d.t_warmup)

        # features, part 1 (arrival with labels up to t-1)
        lab_prev = labeled[:n_t].nonzero().squeeze(1)
        t_feat = source.before_reveal(gv, n_prev, lab_prev, y[lab_prev])

        # coefficients of this step; at the first step after the warm-up all chains are rebuilt
        coef = C.coefficients_at(t, d, tuned)
        rebuild = tuned is not None and t == d.t_warmup + 1
        rec.update(coef=coef, rebuilt=rebuild)

        # --- 1. experts BEFORE this step's labels (prequential) ---------------------------------------------------
        # the features the experts see before the new labels: raw features, or FUSE after the arrival update
        H1 = st.x_dev[:n_t] if d.input_source == "raw" else C.zscore(source.f.S[:n_t])
        Pe1 = {}
        if lab_prev.numel():
            agg1, _ = C.aggregate(gv, H1, coef, d, device)
            agg1_proto = C.aggregate(gv, H1, C.coefficients_at(t - 1, d, tuned), d, device)[0] if rebuild else agg1
            v_pre = 2 * t + (1 if d.input_source == "raw" else 0)       # raw: same features -> reuse the kNN graph
            shared1 = shared_experts(experts, agg1, gv, lab_prev, y[lab_prev], st.C, knn, v_pre, device, shared_t)
            Pe1 = {m: chain_expert_probs(ch, shared1, H1, agg1_proto, gv, st.C, device, T_[m])
                   for m, ch in chains.items() if ch.experts and ch.cg is not None}

        # --- 2. reveal; prequential loss -> hedge weights -----------------------------------------------------
        new_lab = C.reveal_scarce(st, labeled_np, n_prev, n_t, d.k_labels, d.topup, reveal_rng)
        rev = torch.from_numpy(new_lab).to(device)
        fresh = rev[rev >= n_prev]
        for m, P1 in Pe1.items():
            ch = chains[m]
            if fresh.numel() and all(e in P1 for e in ch.experts):
                t0 = C.synced_clock(device)
                ch.buffer.add(torch.stack([P1[e][fresh] for e in ch.experts], 1), st.y_dev[fresh], t)
                ch.combiner.refit(ch.buffer, t)
                T_[m]["pseudo"] += C.synced_clock(device) - t0
        Pe1 = shared1 = agg1 = agg1_proto = H1 = None              # prequential predictions are no longer needed
        labeled_np[new_lab] = True
        labeled[rev] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        unl = ~labeled[:n_t] & ~st.is_context_dev[:n_t]
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(len(new_lab)))

        # features, part 2; aggregation with this step's coefficients
        t0 = C.synced_clock(device)
        H = source.features(gv, n_prev, rev, lab_idx, y[lab_idx])
        rec["time_features"] = t_feat + C.synced_clock(device) - t0
        agg, rec["time_aggregate"] = C.aggregate(gv, H, coef, d, device)
        agg_proto = C.aggregate(gv, H, C.coefficients_at(t - 1, d, tuned), d, device)[0] if rebuild else agg

        # --- 3. self-training teacher = the "none" full-graph GCN ---------------------------------------------
        valid_idx = torch.arange(n_t, device=device)[st.is_valid_dev[:n_t]]
        select = C.make_selector(d, H, gv.A_hat, y, valid_idx)
        if "self_training" in chains or "none" in full_methods:
            teacher = C.train_full_gcn(st, gv, H, lab_idx, select, seed, d, device)
            if "self_training" in chains:
                T_["self_training"]["pseudo"] += teacher[2]["train"] + teacher[3]

        # --- 4. pseudo-labels of every chain ------------------------------------------------------------------
        shared2 = shared_experts(experts, agg, gv, lab_idx, y[lab_idx], st.C, knn, 2 * t + 1, device, shared_t)
        make_pseudo_labels(chains, st, gv, H, agg_proto, labeled, lab_idx, unl, shared2,
                           None if teacher is None else teacher[0], d, device, T_)
        for e in ("lp", "ls"):
            rec[f"time_expert_{e}"] = shared_t[e]
            for m, ch in chains.items():
                if e in ch.experts:
                    T_[m]["pseudo"] += shared_t[e]

        # --- 5. level 1: quality of the pseudo-labels ---------------------------------------------------------
        for m, ch in chains.items():
            if m != "none":
                pseudo_label_quality(rec, m, ch.P, ch.sel, unl, y, st.C, ch.tau)
        ens = chains.get("ensemble")
        if ens is not None and ens.Pe:
            rec["ensemble_weights"] = {e: round(float(w), 4) for e, w in zip(ens.experts, ens.combiner.w)}
            for e, Pe in ens.Pe.items():
                conf, pred = Pe.max(1)
                s_ = unl & (conf >= ens.tau)
                rec[f"inens_{e}_acc"] = (pred[unl] == y[unl]).float().mean().item() if unl.any() else None
                rec[f"inens_{e}_cov"] = s_.float().sum().item() / max(int(unl.sum()), 1)
                rec[f"inens_{e}_prec"] = (pred[s_] == y[s_]).float().mean().item() if s_.any() else None

        for ch in chains.values():                              # expert outputs: only needed for the diagnostics
            ch.Pe = None
        Pe = conf = pred = None
        shared2 = None
        # --- 6. every chain's condensed graph; cond_gcn experts for the next step -----------------------------
        for m, ch in chains.items():
            ch.cg, budget, tcl = C.condense(st, t, gv, agg, labeled, d, device, prev=None if rebuild else ch.cg,
                                            P=ch.P, tau=ch.tau, elig=ch.elig, H=H)
            rec.update({f"time_{m}_cluster": tcl, f"time_{m}_condense": rec["time_aggregate"] + tcl,
                        f"{m}_n_syn": int(ch.cg.feat.shape[0])})
            if ch.cond_model is not None:
                t0 = C.synced_clock(device)
                ch.cond_model.fit(ch.cg)
                T_[m]["condfit"] = C.synced_clock(device) - t0
            rec["budget"] = budget
        for m in methods:
            rec[f"time_{m}_pseudo"], rec[f"time_{m}_condfit"] = T_[m]["pseudo"], T_[m]["condfit"]
        if "oracle" in chains:
            rec["time_oracle_pseudo"] = rec["time_ensemble_pseudo"]

        # --- 7. level 2 ---------------------------------------------------------------------------------------
        if t % d.eval_every == 0 or t == d.T:
            rec["evaluated"] = True
            unl_, main, base = C.node_groups(st, n_t, labeled, d.select)
            arrived = torch.arange(n_t, device=device)
            any_pl = torch.zeros_like(unl)
            for ch in chains.values():
                any_pl |= ch.sel
            base.update(shared=arrived[main & ~any_pl])
            if ens is not None:
                base.update(shared_ens=arrived[main & ~ens.sel])
            rec.update({f"n_{g}": int(i.numel()) for g, i in base.items()})
            full_probs = {}
            for m in full_methods:
                ch = chains[m]
                if m == "none":
                    prob, pred, tf, tp, _ = teacher
                else:
                    ps = ch.sel.nonzero().squeeze(1)
                    conf, plab = ch.P.max(1)
                    prob, pred, tf, tp, _ = C.train_full_gcn(st, gv, H, lab_idx, select, seed, d, device,
                                                             ps, plab[ps], conf[ps])
                groups = dict(base, pl=arrived[main & ch.sel], nopl=arrived[main & ~ch.sel])
                C.score_into(rec, f"{m}_full", prob, pred, y, groups, st.C)
                full_probs[m] = prob
                rec.update({f"time_{m}_full_train": tf["train"], f"time_{m}_full_select": tf["select"],
                            f"time_{m}_full_predict": tp,
                            f"time_{m}_full_total": rec["time_features"] + rec[f"time_{m}_pseudo"] + tf["train"] + tp})
            for m, ch in chains.items():
                groups = dict(base, pl=arrived[main & ch.sel], nopl=arrived[main & ~ch.sel])
                rec[f"n_{m}_pl_main"] = int(groups["pl"].numel())
                probs, times, _ = C.train_condensed_gcns(ch.cg, H, gv, select, seed, d, st.C, device)
                C.score_runs(rec, f"{m}_cond", probs, times, y, groups, st.C, full_probs.get(m),
                             ("unlab", "shared", "shared_ens"))
                rec[f"time_{m}_cond_total"] = (rec["time_features"] + rec[f"time_{m}_pseudo"]
                                               + rec[f"time_{m}_condfit"] + rec[f"time_{m}_condense"]
                                               + rec[f"time_{m}_cond_train"] + rec[f"time_{m}_cond_predict"])

        if t == d.t_warmup and tuned is None:                  # one tuning for the run, on the input features
            tuned = C.tune_gecc(st, t, gv, H, labeled, d, seed, d.input_source, device, log.info)
            rec.update(time_tuning=tuned["seconds"], tuned_coef=tuned["coef"], tuning_cached=tuned["cached"])
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        C.save_state(paths["state"], dict(t=t, labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(),
                                          rng=C.rng_state(), tuned=tuned, source=source.state(),
                                          chains={m: ch.state() for m, ch in chains.items()}))
        log.info(step_line(rec, methods))

    rows = C.read_steps(paths["steps"])
    keys, pairs = [], []
    for m in methods:
        keys += [f"{m}_cond_{g}_acc" for g in ("unlab", "shared", "shared_ens", "pl", "nopl", "test")]
        keys += [f"{m}_cond_unlab_macro_f1", f"time_{m}_cond_total", f"{m}_pl_n", f"{m}_pl_cov", f"{m}_pl_prec",
                 f"{m}_pl_acc", f"time_{m}_pseudo"]
        pairs.append((f"{m}_cond", f"time_{m}_cond_total", True))
        if m in full_methods:
            keys += [f"{m}_full_{g}_acc" for g in ("unlab", "shared", "shared_ens", "test")] + [f"time_{m}_full_total"]
            pairs.append((f"{m}_full", f"time_{m}_full_total", False))
    summ = C.summarise(rows, name, d.dataset, seed, (time.time() - t_run) / 60, d.t_warmup, keys, pairs, tuned)
    json.dump(dict(summ, script_version=SCRIPT_VERSION, methods=methods), open(paths["summary"], "w"), indent=1,
              default=str)
    open(paths["done"], "w").close()
    C.write_summary_csv(d.results)
    log.info(f"[done] {name}")


def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    if a.list:
        for ds in a.datasets:
            for dd in sorted(glob.glob(os.path.join(a.results, f"{ds}_bl3_*"))):
                print(f"  {os.path.basename(dd):80s} {C.status(a.results, os.path.basename(dd))}")
        return
    for ds in a.datasets:
        print(f"[data] loading {ds} from {a.data} ...", flush=True)
        raw = C.load_dataset(ds, a.data, print)
        for seed in a.seeds:
            run(a, ds, seed, raw)


if __name__ == "__main__":
    main()
