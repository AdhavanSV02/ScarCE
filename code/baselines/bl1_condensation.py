#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bl1_condensation.py - Baseline 1 on several datasets: GRAPH CONDENSATION and the EVOLVING condensed graph
==========================================================================================================
Multi-dataset version of baseline1.py (same baseline, same measures; that file is unchanged). Datasets:
ogbn-arxiv-real, ogbn-products, reddit, tmall (--datasets a,b,c). Stream, split, labels, context nodes, GECC and the
warm-up tuning of GECC's coefficients are in bl_common.py, shared with baselines 2 and 3.

Part (i)  graph condensation: is training on the condensed graph G~_t far cheaper than on G_t, with comparable
          accuracy?                                         models FULL (GCN on G_t) vs EVO (GCN on the evolving G~_t)
Part (ii) evolving condensed graph: why not train once and keep predicting?
          FROZEN_FULL / FROZEN_COND: GCNs trained once at --freeze_step (default 1) on G_1 / G~_1, only predicting later
          SCRATCH: a condensed graph rebuilt from scratch at every step (vs evolving G~_{t-1})
Setting   scarce labels (k per class per step), no pseudo-labels. Input features: raw if the dataset has them,
          else FUSE (--features auto | raw | fuse); Tmall is featureless.
Scores    every model predicts the arrived unlabelled nodes; groups unlab (MAIN: labels never used by any model),
          unlab_train, valid (used to pick the best epoch), test. Context nodes are never scored.
Measures  acc, micro_f1, macro_f1; fid / kl against FULL; rel_micro_f1 / rel_macro_f1 = 100 * model / FULL (DyGC);
          storage of G_t and G~_t; epochs per second.
Times     time_features, time_aggregate, time_<m>_cluster / _condense / _train / _select / _predict / _total
          (EVO, SCRATCH: features + condense + train + predict; FULL: features + train + predict; FROZEN: predict);
          time_tuning at the end of the warm-up (charged to the condensed graphs in the cumulative times).
Warm-up   steps 1..t_w use GECC's default coefficients; at the end of step t_w they are tuned on validation (see
          bl_common.py); from step t_w + 1 the tuned ones are used and G~ is rebuilt from scratch. Means in the summary
          are over the steps after the warm-up; warm-up steps are marked ("warmup": true) in steps_<run>.jsonl.
Output    <results>/<run>/  run = <dataset>_bl1_<features>_scarce_k<k>_<split>_sel-valid_T<T>_s<seed>
          config_, steps_ (one line per step), state_ (checkpoint every step), log_, summary_<run>.json, DONE;
          <results>/summary.csv.  Resume: run the same command again.
Usage     python bl1_condensation.py --datasets ogbn-arxiv-real,reddit,tmall --seeds 1
"""

import argparse
import copy
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bl_common as C                                                          # noqa: E402

SCRIPT_VERSION = "2026-11-27a"   # --no_full, budget in the run name (non-default budgets)
MODELS = ["full", "evo", "scratch", "frozen_full", "frozen_cond"]
SHORT = dict(full="G", evo="G~evo", scratch="G~scr", frozen_full="frozG", frozen_cond="frozG~")
RESUME_KEYS = ["split", "T", "k_labels", "topup", "reduction_rate", "warmup_frac", "tune", "tune_runs",
               "tune_select_every", "select", "select_every", "epochs", "hidden", "lr", "wd", "eval_runs", "eval_every",
               "freeze_step", "scratch", "input_source", "no_full"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p, "bl1")
    p.add_argument("--features", choices=["auto", "raw", "fuse"], default="auto",
                   help="input features: auto = raw if the dataset has them, else FUSE")
    p.add_argument("--freeze_step", type=int, default=1, help="step at which the frozen models are trained once")
    p.add_argument("--scratch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no_full", action="store_true",
                   help="skip the GCN on the full graph G_t and the frozen full-graph model (condensed graphs only); "
                        "the full graph does not depend on the budget, so its reference comes from the default-budget run")
    return C.finalize_args(p.parse_args(argv))


def run_name(d, seed):
    sel = "" if d.select == "none" else f"_sel-{d.select}" + ("" if d.select_every == 1 else str(d.select_every))
    frz = "" if d.freeze_step == 1 else f"_freeze{d.freeze_step}"
    nf = "_nofull" if d.no_full else ""
    return f"{d.dataset}_bl1_{d.input_source}_scarce_k{d.k_labels}{C.budget_tag(d)}_{d.split}{sel}{frz}{nf}_T{d.T}_s{seed}"


def step_line(r):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = (f"[t={r['t']:03d}{'w' if r['warmup'] else ' '}] n={r['n']:,} lab={r['n_lab']:,} G~={r['n_syn']}/{r['budget']}"
         f" build {r['time_evo_condense']:.2f}s")
    if r.get("evaluated"):
        accs = " ".join(f"{SHORT[m]} {pc(r.get(f'{m}_unlab_acc'))}" for m in MODELS if f"{m}_unlab_acc" in r)
        s += f" | unlab({r['n_unlab']:,}) acc {accs} | fid G~evo {pc(r.get('evo_unlab_fid'))}"
        if "time_full_total" in r:
            s += f" | time G {r['time_full_total']:.2f}s G~evo {r['time_evo_total']:.2f}s ({r['speedup_evo']:.1f}x)"
        else:
            s += f" | time G~evo {r['time_evo_total']:.2f}s"
    return s


def run(a, name_ds, seed, raw):
    d = C.dataset_args(a, name_ds)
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
    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  features {d.input_source}  warm-up 1..{d.t_warmup}"
             f"  GECC default {d.gecc_default} ({d.gecc_default_source})")
    for m in log0:
        log.info(m)
    C.GPU_CSR["on"] = bool(d.no_full)
    if d.no_full:
        log.info("[no_full] the full-graph GCN and the frozen full-graph model are skipped: condensed graphs only")
    C.to_device(st, device)
    C.write_config(paths, d, st, dict(script_version=SCRIPT_VERSION))

    C.seed_everything(seed)
    source = C.SOURCES[d.input_source](st, d, device, seed)
    reveal_rng = np.random.RandomState(seed + 1)
    start, labeled_np, cg_evo, frozen, tuned = 1, np.zeros(st.N, bool), None, None, None
    if os.path.exists(paths["state"]):
        s = torch.load(paths["state"], map_location="cpu", weights_only=False)
        C.set_rng_state(s["rng"])
        reveal_rng.set_state(s["reveal_rng"])
        labeled_np, cg_evo, frozen, tuned = s["labeled"], C.cg_load(s["cg_evo"], device), s["frozen"], s["tuned"]
        source.load(s["source"])
        start = s["t"] + 1
        log.info(f"[resume] {len(C.read_steps(paths['steps'], s['t']))} steps done -> continuing at step {start}")
    else:
        C.read_steps(paths["steps"], 0)
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    select = prob_full = pred_full = full_model = evo_models = probs = gv = agg = cg_scr = None
    for t in range(start, d.T + 1):
        # drop the previous step's GPU tensors (graph view, best-epoch selector holding its adjacency, predictions)
        select = prob_full = pred_full = full_model = evo_models = probs = gv = agg = cg_scr = None
        C.free_step_memory(device)
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t = int(st.n_t[t - 1]), int(st.n_t[t])
        gv = C.graph_at(st, t)
        y = st.y_dev[:n_t]
        rec = dict(t=t, n=n_t, m=int(st.m_t[t]), warmup=t <= d.t_warmup, new_nodes=n_t - n_prev)

        # features (part 1: arrival with the labels up to t-1), labels of this step, features (part 2)
        lab_prev = labeled[:n_t].nonzero().squeeze(1)
        t_feat = source.before_reveal(gv, n_prev, lab_prev, y[lab_prev])
        new_lab = C.reveal_scarce(st, labeled_np, n_prev, n_t, d.k_labels, d.topup, reveal_rng)
        labeled_np[new_lab] = True
        new_lab_t = torch.from_numpy(new_lab).to(device)
        labeled[new_lab_t] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        t0 = C.synced_clock(device)
        X = source.features(gv, n_prev, new_lab_t, lab_idx, y[lab_idx])
        rec["time_features"] = t_feat + C.synced_clock(device) - t0
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(len(new_lab)))

        # condensed graphs with the coefficients of this step (defaults in the warm-up, tuned after it)
        coef = C.coefficients_at(t, d, tuned)
        if tuned is not None and t == d.t_warmup + 1:
            cg_evo, rec["rebuilt"] = None, True                       # new feature space -> rebuild from scratch
        rec["coef"] = coef
        agg, rec["time_aggregate"] = C.aggregate(gv, X, coef, d, device)
        if "A_hat_build_sec" in gv._c:                                  # big graphs: adjacency built on the CPU
            rec["time_adj_build_cpu"] = gv._c["A_hat_build_sec"]
        cg_evo, budget, t_cl = C.condense(st, t, gv, agg, labeled, d, device, prev=cg_evo, H=X)
        rec.update(budget=budget, n_syn=int(cg_evo.feat.shape[0]), time_evo_cluster=t_cl,
                   time_evo_condense=rec["time_aggregate"] + t_cl,
                   storage_full_mb=C.megabytes(X, gv.lo, gv.hi), storage_evo_mb=C.megabytes(cg_evo.feat, cg_evo.labels))
        cg_scr = None
        if d.scratch:
            cg_scr, _, t_cl2 = C.condense(st, t, gv, agg, labeled, d, device, prev=None, H=X)
            rec.update(time_scratch_cluster=t_cl2, time_scratch_condense=rec["time_aggregate"] + t_cl2,
                       n_syn_scratch=int(cg_scr.feat.shape[0]))

        # train and score
        if t % d.eval_every == 0 or t == d.T or t == d.freeze_step:
            rec["evaluated"] = True
            unl, main, groups = C.node_groups(st, n_t, labeled, d.select)
            rec.update({f"n_{g}": int(i.numel()) for g, i in groups.items()})
            select = C.make_selector(d, X, gv.A_hat, y, groups["valid"])
            if not d.no_full:
                prob_full, pred_full, tf, tp, full_model = C.train_full_gcn(st, gv, X, lab_idx, select, seed, d, device)
                C.score_into(rec, "full", prob_full, pred_full, y, groups, st.C)
                rec.update(full_device=tf.get("device"), time_full_train=tf["train"], time_full_select=tf["select"],
                           time_full_predict=tp, time_full_total=rec["time_features"] + tf["train"] + tp,
                           full_epochs_per_s=d.epochs / max(tf["train"], 1e-9))
            probs, times, evo_models = C.train_condensed_gcns(cg_evo, X, gv, select, seed, d, st.C, device)
            C.score_runs(rec, "evo", probs, times, y, groups, st.C, prob_full)
            rec["time_evo_total"] = rec["time_features"] + rec["time_evo_condense"] + rec["time_evo_train"] \
                + rec["time_evo_predict"]
            rec["evo_epochs_per_s"] = d.epochs / max(rec["time_evo_train"], 1e-9)
            if not d.no_full:
                rec["speedup_evo"] = rec["time_full_total"] / max(rec["time_evo_total"], 1e-9)
                rec["dygc_train_speedup"] = rec["evo_epochs_per_s"] / rec["full_epochs_per_s"]
            if cg_scr is not None:
                probs, times, _ = C.train_condensed_gcns(cg_scr, X, gv, select, seed, d, st.C, device)
                C.score_runs(rec, "scratch", probs, times, y, groups, st.C, prob_full)
                rec["time_scratch_total"] = rec["time_features"] + rec["time_scratch_condense"] \
                    + rec["time_scratch_train"] + rec["time_scratch_predict"]
                if not d.no_full:
                    rec["speedup_scratch"] = rec["time_full_total"] / max(rec["time_scratch_total"], 1e-9)
            if t == d.freeze_step:                                         # the frozen models are made here, once
                frozen = dict(t=t, full=None if d.no_full else copy.deepcopy(full_model).cpu().state_dict(),
                              cond=[copy.deepcopy(m).cpu().state_dict() for m in evo_models], d_in=X.shape[1])
                rec.update(freeze_here=True, freeze_train_cond=rec["time_evo_train"])
                if not d.no_full:
                    rec["freeze_train_full"] = tf["train"]
            if frozen is not None and frozen["full"] is not None:
                m = C.GCN(frozen["d_in"], d.hidden, st.C, dropout=0.5).to(device)
                m.load_state_dict(frozen["full"])
                prob, pred, tpf = C.predict_timed(m, X, gv.A_hat, device)
                C.score_into(rec, "frozen_full", prob, pred, y, groups, st.C, prob_full)
                rec["time_frozen_full_predict"] = tpf
            if frozen is not None:
                fp, ft = [], []
                for sd in frozen["cond"]:
                    m = C.GCN(frozen["d_in"], d.hidden, st.C).to(device)
                    m.load_state_dict(sd)
                    prob, pred, tpc = C.predict_timed(m, X, gv.A_hat, device)
                    fp.append((prob, pred))
                    ft.append(dict(train=0.0, select=0.0, predict=tpc))
                C.score_runs(rec, "frozen_cond", fp, ft, y, groups, st.C, prob_full)
                rec.pop("time_frozen_cond_train", None), rec.pop("time_frozen_cond_select", None)
            for mname in ("evo", "scratch", "frozen_full", "frozen_cond"):
                for met in ("micro_f1", "macro_f1"):
                    c_, f_ = rec.get(f"{mname}_unlab_{met}"), rec.get(f"full_unlab_{met}")
                    if c_ is not None and f_:
                        rec[f"{mname}_rel_{met}"] = 100 * c_ / f_

        # end of the warm-up: tune GECC's coefficients on what has arrived (used from step t_w + 1)
        if t == d.t_warmup and tuned is None:
            tuned = C.tune_gecc(st, t, gv, X, labeled, d, seed, d.input_source, device, log.info)
            rec.update(time_tuning=tuned["seconds"], tuned_coef=tuned["coef"], tuning_cached=tuned["cached"])
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        C.save_state(paths["state"], dict(t=t, labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(),
                                          rng=C.rng_state(), cg_evo=C.cg_state(cg_evo), frozen=frozen, tuned=tuned,
                                          source=source.state()))
        log.info(step_line(rec))

    rows = C.read_steps(paths["steps"])
    keys = [f"{m}_{g}_{k}" for m in MODELS for g in ("unlab", "test") for k in ("acc", "macro_f1")] + \
           [f"{m}_unlab_fid" for m in MODELS[1:]] + ["time_features", "time_evo_condense", "time_evo_total",
                                                    "time_scratch_condense", "time_scratch_total", "time_full_total",
                                                    "speedup_evo", "speedup_scratch"]
    summ = C.summarise(rows, name, d.dataset, seed, (time.time() - t_run) / 60, d.t_warmup, keys,
                       [("evo", "time_evo_total", True), ("scratch", "time_scratch_total", True)]
                       + ([] if d.no_full else [("full", "time_full_total", False)]), tuned)
    json.dump(dict(summ, script_version=SCRIPT_VERSION), open(paths["summary"], "w"), indent=1, default=str)
    open(paths["done"], "w").close()
    C.write_summary_csv(d.results)
    log.info(f"[done] {name}")


def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    if a.list:
        for ds in a.datasets:
            for dd in sorted(glob.glob(os.path.join(a.results, f"{ds}_bl1_*"))):
                print(f"  {os.path.basename(dd):75s} {C.status(a.results, os.path.basename(dd))}")
        return
    for ds in a.datasets:
        print(f"[data] loading {ds} from {a.data} ...", flush=True)
        raw = C.load_dataset(ds, a.data, print)
        for seed in a.seeds:
            run(a, ds, seed, raw)


if __name__ == "__main__":
    main()
