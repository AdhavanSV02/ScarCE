#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
bl2_features.py - Baseline 2 on several datasets: FUSE-GENERATED FEATURES in the featureless setting
=====================================================================================================
Multi-dataset version of baseline2_features.py (same baseline and measures; that file is unchanged).
Datasets: ogbn-arxiv-real, ogbn-products, reddit, tmall (--datasets a,b,c); stream, split, labels, context nodes,
GECC and warm-up tuning from bl_common.py (shared with baselines 1 and 3).

Feature sources (--features; 'raw' is skipped on a dataset without features, e.g. Tmall)
  raw (reference), fuse (incremental, uses the revealed labels), deepwalk (warm start), fastrp, degree (floor);
  each with its published default dimension (FUSE 150, DeepWalk 128, FastRP 128, degree 4).
Feature-unaware: label propagation on G_t with the revealed labels (lp).
Every source, every step: features made / updated (timed); GECC builds its evolving condensed graph; at evaluated
steps eval_runs GCNs on G~_t and one GCN on G_t (note (ii): also on the original graph) predict on G_t.
Warm-up tuning: GECC's coefficients are tuned SEPARATELY FOR EVERY FEATURE SOURCE at the end of the warm-up (so no
source is favoured), each charged its own tuning time.
Measures  per source and group (unlab = MAIN, unlab_train, valid, test): acc, micro_f1, macro_f1; fid / kl of the
          G~ GCN against the G GCN with the same features; rel_* = 100 * G~ / G.
Times     time_<f>_features, _aggregate, _cluster, _condense, _cond_train / _select / _predict / _total,
          _full_train / _select / _predict / _total, speedup_<f>; time_lp; time_tuning_<f> at the end of the warm-up.
Output    <results>/<run>/  run = <dataset>_bl2_<sources>_scarce_k<k>_<split>_sel-valid_T<T>_s<seed>;
          checkpoint every --checkpoint_every steps (it holds the FUSE and DeepWalk tables).
Usage     python bl2_features.py --datasets ogbn-arxiv-real,reddit,tmall --seeds 1
"""

import argparse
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
from stream_egc import label_propagation                                       # noqa: E402

SCRIPT_VERSION = "2026-11-27a"   # budget in the run name (non-default budgets)   # b: --no_full, --dw_walks / --dw_walk_len, per-step memory release
ALL = ["raw", "fuse", "deepwalk", "fastrp", "degree"]
RESUME_KEYS = ["split", "T", "k_labels", "topup", "reduction_rate", "warmup_frac", "tune", "tune_runs",
               "tune_select_every", "select", "select_every", "epochs", "hidden", "lr", "wd", "eval_runs", "eval_every",
               "sources", "no_full", "dw_walks", "dw_walk_len"]


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_common_args(p, "bl2")
    p.add_argument("--features", default=",".join(ALL), help="comma list of: " + ", ".join(ALL))
    p.add_argument("--checkpoint_every", type=int, default=5)
    p.add_argument("--no_full", action="store_true",
                   help="skip the GCN on the full graph G_t (only the condensed graphs + label propagation); for graphs\n"
                        "too large to retrain on every evaluated step (ogbn-products), whose full-graph reference comes\n"
                        "from baseline 1")
    p.add_argument("--dw_walks", type=int, default=C.DeepWalkSource.walks, help="DeepWalk: walks per source node")
    p.add_argument("--dw_walk_len", type=int, default=C.DeepWalkSource.walk_len, help="DeepWalk: walk length")
    a = C.finalize_args(p.parse_args(argv))
    a.features = [f.strip() for f in a.features.split(",") if f.strip()]
    return a


def run_name(d, seed):
    sel = "" if d.select == "none" else f"_sel-{d.select}" + ("" if d.select_every == 1 else str(d.select_every))
    src = "all" if d.sources == [f for f in ALL if f in d.sources] and len(d.sources) >= 4 else "-".join(d.sources)
    dw = "" if "deepwalk" not in d.sources or (d.dw_walks, d.dw_walk_len) == (C.DeepWalkSource.walks,
                                                                             C.DeepWalkSource.walk_len) \
        else f"_dw{d.dw_walks}x{d.dw_walk_len}"
    nf = "_nofull" if d.no_full else ""
    return f"{d.dataset}_bl2_{src}{dw}_scarce_k{d.k_labels}{C.budget_tag(d)}_{d.split}{sel}{nf}_T{d.T}_s{seed}"


def step_line(r, sources):
    pc = lambda v: "  -  " if v is None else f"{100 * v:5.1f}"
    s = f"[t={r['t']:03d}{'w' if r['warmup'] else ' '}] n={r['n']:,} lab={r['n_lab']:,}"
    if r.get("evaluated"):
        s += f" | unlab({r['n_unlab']:,}) acc G~/G:" + "".join(
            f" {f} {pc(r.get(f'{f}_cond_unlab_acc'))}/{pc(r.get(f'{f}_full_unlab_acc'))}" for f in sources)
        s += f" lp {pc(r.get('lp_unlab_acc'))}"
    s += " | feature s:" + "".join(f" {f} {r[f'time_{f}_features']:.2f}" for f in sources if f != "raw")
    return s


def run(a, name_ds, seed, raw):
    d = C.dataset_args(a, name_ds)
    device = torch.device(d.device)
    log0 = []
    st = C.build_stream(raw, d, seed, log0.append)
    d.sources = [f for f in a.features if not (f == "raw" and st.x is None)]
    name = run_name(d, seed)
    out = os.path.join(d.results, name)
    os.makedirs(out, exist_ok=True)
    paths = C.run_files(out, name)
    if C.status(d.results, name) == "DONE":
        print(f"[skip] {name} (DONE)")
        return
    log = C.make_logger(paths["log"])
    C.check_config(paths, d, RESUME_KEYS, log)
    log.info(f"[run] {name}  device={device}  script {SCRIPT_VERSION}  sources {d.sources}  warm-up 1..{d.t_warmup}")
    for m in log0:
        log.info(m)
    if st.x is None and "raw" in a.features:
        log.info(f"[data] {name_ds} has no raw features -> the raw reference is skipped")
    C.to_device(st, device)
    C.GPU_CSR["on"] = bool(d.no_full)
    if "raw" not in d.sources:                                   # raw features unused: keep them off the GPU
        st.x_dev = None
    C.write_config(paths, d, st, dict(script_version=SCRIPT_VERSION))

    C.seed_everything(seed)
    sources = {f: C.SOURCES[f](st, d, device, seed) for f in d.sources}
    if "deepwalk" in sources:                                      # reduced DeepWalk for very large graphs
        sources["deepwalk"].walks, sources["deepwalk"].walk_len = d.dw_walks, d.dw_walk_len
    if d.no_full:
        log.info("[no_full] the full-graph GCN is skipped: condensed graphs and label propagation only")
    C.seed_everything(seed)
    reveal_rng = np.random.RandomState(seed + 1)
    start, labeled_np, conds, tuned = 1, np.zeros(st.N, bool), {}, {}
    if os.path.exists(paths["state"]):
        s = torch.load(paths["state"], map_location="cpu", weights_only=False)
        C.set_rng_state(s["rng"])
        reveal_rng.set_state(s["reveal_rng"])
        labeled_np, tuned = s["labeled"], s["tuned"]
        conds = {f: C.cg_load(c, device) for f, c in s["conds"].items()}
        for f, src in sources.items():
            src.load(s["sources"].get(f))
        start = s["t"] + 1
        log.info(f"[resume] {len(C.read_steps(paths['steps'], s['t']))} steps done -> continuing at step {start}")
    else:
        C.read_steps(paths["steps"], 0)
    labeled = torch.from_numpy(labeled_np).to(device)

    t_run = time.time()
    gv = feats = X = agg = select = probs = P = None
    for t in range(start, d.T + 1):
        gv = feats = X = agg = select = probs = P = None             # drop the previous step's tensors first
        C.free_step_memory(device)
        t_step = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        n_prev, n_t = int(st.n_t[t - 1]), int(st.n_t[t])
        gv = C.graph_at(st, t)
        y = st.y_dev[:n_t]
        rec = dict(t=t, n=n_t, m=int(st.m_t[t]), warmup=t <= d.t_warmup)

        lab_prev = labeled[:n_t].nonzero().squeeze(1)
        t_before = {f: src.before_reveal(gv, n_prev, lab_prev, y[lab_prev]) for f, src in sources.items()}
        new_lab = C.reveal_scarce(st, labeled_np, n_prev, n_t, d.k_labels, d.topup, reveal_rng)
        labeled_np[new_lab] = True
        new_lab_t = torch.from_numpy(new_lab).to(device)
        labeled[new_lab_t] = True
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        rec.update(n_lab=int(lab_idx.numel()), n_new_lab=int(len(new_lab)))

        feats = {}
        for f, src in sources.items():
            t0 = C.synced_clock(device)
            feats[f] = src.features(gv, n_prev, new_lab_t, lab_idx, y[lab_idx])
            rec[f"time_{f}_features"] = t_before[f] + C.synced_clock(device) - t0

        for k_ in ("A_raw", "csr", "A_raw_csr"):                    # only the feature sources need these: free
            gv._c.pop(k_, None)                                       # them before the aggregation (big graphs)
        C.free_step_memory(device)
        for f, X in feats.items():
            coef = C.coefficients_at(t, d, tuned.get(f))
            if tuned.get(f) is not None and t == d.t_warmup + 1:
                conds[f] = None
                rec[f"{f}_rebuilt"] = True
            agg, ta = C.aggregate(gv, X, coef, d, device)
            conds[f], budget, tc = C.condense(st, t, gv, agg, labeled, d, device, prev=conds.get(f), H=X)
            rec.update({f"{f}_coef": coef, f"time_{f}_aggregate": ta, f"time_{f}_cluster": tc,
                        f"time_{f}_condense": ta + tc, f"{f}_n_syn": int(conds[f].feat.shape[0]),
                        f"storage_{f}_cond_mb": C.megabytes(conds[f].feat, conds[f].labels)})
            rec["budget"] = budget

        if t % d.eval_every == 0 or t == d.T:
            rec["evaluated"] = True
            unl, main, groups = C.node_groups(st, n_t, labeled, d.select)
            rec.update({f"n_{g}": int(i.numel()) for g, i in groups.items()})
            for f, X in feats.items():
                select = C.make_selector(d, X, gv.A_hat, y, groups["valid"])
                if d.no_full:
                    probs, times, _ = C.train_condensed_gcns(conds[f], X, gv, select, seed, d, st.C, device)
                    C.score_runs(rec, f"{f}_cond", probs, times, y, groups, st.C, None)
                    rec[f"time_{f}_cond_total"] = (rec[f"time_{f}_features"] + rec[f"time_{f}_condense"]
                                                   + rec[f"time_{f}_cond_train"] + rec[f"time_{f}_cond_predict"])
                    probs = None
                    continue
                prob_full, pred_full, tf, tp, _ = C.train_full_gcn(st, gv, X, lab_idx, select, seed, d, device)
                rec[f"{f}_full_device"] = tf.get("device")
                C.score_into(rec, f"{f}_full", prob_full, pred_full, y, groups, st.C)
                rec.update({f"time_{f}_full_train": tf["train"], f"time_{f}_full_select": tf["select"],
                            f"time_{f}_full_predict": tp})
                probs, times, _ = C.train_condensed_gcns(conds[f], X, gv, select, seed, d, st.C, device)
                C.score_runs(rec, f"{f}_cond", probs, times, y, groups, st.C, prob_full)
                rec[f"time_{f}_cond_total"] = (rec[f"time_{f}_features"] + rec[f"time_{f}_condense"]
                                               + rec[f"time_{f}_cond_train"] + rec[f"time_{f}_cond_predict"])
                rec[f"time_{f}_full_total"] = rec[f"time_{f}_features"] + tf["train"] + tp
                rec[f"speedup_{f}"] = rec[f"time_{f}_full_total"] / max(rec[f"time_{f}_cond_total"], 1e-9)
                for met in ("micro_f1", "macro_f1"):
                    c_, f_ = rec.get(f"{f}_cond_unlab_{met}"), rec.get(f"{f}_full_unlab_{met}")
                    if c_ is not None and f_:
                        rec[f"{f}_rel_{met}"] = 100 * c_ / f_
            t0 = C.synced_clock(device)
            P = label_propagation(gv.A_hat, lab_idx, y[lab_idx], st.C, 0.9, 30, 0.05)
            rec["time_lp"] = C.synced_clock(device) - t0
            C.score_into(rec, "lp", P, P.argmax(1), y, groups, st.C)

        if t == d.t_warmup:                                       # tune every source on what has arrived
            for f, X in feats.items():
                if tuned.get(f) is None:
                    tuned[f] = C.tune_gecc(st, t, gv, X, labeled, d, seed, f, device, log.info)
                rec[f"time_tuning_{f}"], rec[f"tuned_coef_{f}"] = tuned[f]["seconds"], tuned[f]["coef"]
        rec["step_sec"] = time.time() - t_step
        if device.type == "cuda":
            rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)

        with open(paths["steps"], "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if t % d.checkpoint_every == 0 or t == d.T or t == d.t_warmup:
            C.save_state(paths["state"], dict(t=t, labeled=labeled_np.copy(), reveal_rng=reveal_rng.get_state(),
                                              rng=C.rng_state(), conds={f: C.cg_state(c) for f, c in conds.items()},
                                              tuned=tuned, sources={f: s_.state() for f, s_ in sources.items()}))
        log.info(step_line(rec, d.sources))

    rows = C.read_steps(paths["steps"])
    keys = ["lp_unlab_acc", "lp_unlab_macro_f1", "lp_test_acc", "time_lp"]
    pairs = []
    for f in d.sources:
        keys += [f"{f}_{m}_{g}_{k}" for m in ("cond", "full") for g in ("unlab", "test") for k in ("acc", "macro_f1")]
        keys += [f"{f}_cond_unlab_fid", f"speedup_{f}", f"time_{f}_features", f"time_{f}_condense",
                 f"time_{f}_cond_total", f"time_{f}_full_total"]
        pairs += [(f"{f}_cond", f"time_{f}_cond_total", False)]
        if not d.no_full:
            pairs += [(f"{f}_full", f"time_{f}_full_total", False)]
    summ = C.summarise(rows, name, d.dataset, seed, (time.time() - t_run) / 60, d.t_warmup, keys, pairs, None)
    for f in d.sources:                                            # every source carries its own tuning time
        summ["cumulative"][f"{f}_cond"] += tuned.get(f, {}).get("seconds", 0.0)
    summ["tuning"] = {f: {k: v for k, v in tv.items() if k != "grid"} for f, tv in tuned.items()}
    json.dump(dict(summ, script_version=SCRIPT_VERSION), open(paths["summary"], "w"), indent=1, default=str)
    open(paths["done"], "w").close()
    C.write_summary_csv(d.results)
    log.info(f"[done] {name}")


def main():
    a = get_args()
    os.makedirs(a.results, exist_ok=True)
    if a.list:
        for ds in a.datasets:
            for dd in sorted(glob.glob(os.path.join(a.results, f"{ds}_bl2_*"))):
                print(f"  {os.path.basename(dd):75s} {C.status(a.results, os.path.basename(dd))}")
        return
    for ds in a.datasets:
        print(f"[data] loading {ds} from {a.data} ...", flush=True)
        raw = C.load_dataset(ds, a.data, print)
        for seed in a.seeds:
            run(a, ds, seed, raw)


if __name__ == "__main__":
    main()
