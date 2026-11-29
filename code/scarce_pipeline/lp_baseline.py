#!/usr/bin/env python
"""
lp_baseline.py - label propagation on the full graph G_t as a reference for the condensed-graph GCN
====================================================================================================
Replays EXACTLY the stream of a stream_egc.py run (same dataset protocol from run_settings.py, same seed, same
reveal() calls, same split) without features / experts / condensation, and at every evaluation step runs the `lp`
expert of stream_egc.py (Zhou et al. label spreading, alpha 0.9, 30 iterations, eps 0.05) on the induced graph G_t
with the labels revealed so far. Reports acc / macro-F1 / F1 of the positive class on the test nodes that have
arrived, the same metrics as cond_test_* of the experiments.

    python lp_baseline.py --datasets cora citeseer pubmed elliptic --label_modes scarce all --out lp_baseline.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import stream_egc as S                     # noqa: E402
import run_settings as R                   # noqa: E402


def elliptic_from_pyg(path, unlabeled="context"):
    """Elliptic from torch_geometric's processed data.pt (when the 690 MB features CSV is not available).
    Each Elliptic time step is ONE connected component and the rows are grouped by time step, so the time step of a
    node = rank of its component by first row (checked: 49 components, contiguous, step 1 = 7,880 txs)."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    d = torch.load(os.path.join(path, "processed", "data.pt"), weights_only=False)[0]
    x, y, ei = d["x"].numpy().astype(np.float32), d["y"].numpy().astype(np.int64), d["edge_index"].numpy()
    n = len(y)
    k, comp = connected_components(sp.coo_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n)), directed=False)
    assert k == 49, f"expected 49 time-step components, got {k}"
    first = np.array([np.flatnonzero(comp == c)[0] for c in range(k)])
    tstep = (np.argsort(np.argsort(first))[comp] + 1).astype(np.float64)
    y[y == 2] = -1                                                   # PyG: 0 licit, 1 illicit, 2 unknown
    keep = y >= 0 if unlabeled == "drop" else np.ones(n, bool)
    if unlabeled == "class":
        y[y < 0] = 2
    ei, (x, y, tstep) = S._induced(keep, ei, x, y, tstep)
    print(f"[elliptic/pyg] {len(y)} txs ({int((y >= 0).sum())} labelled, illicit={int((y == 1).sum())}), "
          f"{ei.shape[1]} edges, {len(np.unique(tstep))} snapshots")
    return S.RawGraph(x, y, ei, tstep)


def run_one(ds, label_mode, seed, data_root, extra=()):
    flags = R.DATASETS[ds].split() + ["--dataset", ds, "--data_root", data_root, "--seed", str(seed),
                                      "--label_mode", label_mode, "--pseudo", "off", "--feat_mode", "raw",
                                      "--gpu", "-1"] + list(extra)
    a = S.get_args(flags)
    raw = S.load_graph(a)
    st = S.build_stream(raw, a)
    C, T = st.C, st.T
    pos = None
    if C == 2:
        pos = a.pos_class if a.pos_class >= 0 else int(np.argmin(np.bincount(st.y[st.y >= 0], minlength=2)))
    y_t = torch.from_numpy(st.y)
    e_lo, e_hi = st.e_lo, st.e_hi
    test_all = torch.from_numpy(np.nonzero(st.test)[0])
    labeled = torch.zeros(st.N, dtype=torch.bool)
    labeled_np = np.zeros(st.N, bool)
    rng = np.random.RandomState(a.seed + 1)                          # same generator / call order as stream_egc.run
    out = []
    for t in range(1, T + 1):
        n_prev, n_t, m_t = int(st.n_t[t - 1]), int(st.n_t[t]), int(st.m_t[t])
        if n_t == n_prev:
            continue
        rev = S.reveal_all(st, n_prev, n_t) if a.label_mode == "all" else \
            S.reveal(st, labeled_np, n_prev, n_t, a.k_labels, a.topup, rng)
        labeled[torch.from_numpy(rev)] = True
        labeled_np[rev] = True
        if not (t % a.eval_every == 0 or t == T):
            continue
        test_t = test_all[test_all < n_t]
        if not test_t.numel():
            continue
        gv = S.GraphView(e_lo[:m_t], e_hi[:m_t], n_t)
        lab_idx = labeled[:n_t].nonzero().squeeze(1)
        P = S.label_propagation(gv.A_hat, lab_idx, y_t[lab_idx], C, a.lp_alpha, a.lp_iters, a.lp_eps)
        pred = P.argmax(1)
        m = S.cls_metrics(pred[test_t], y_t[test_t], C, pos)
        # how many test nodes have NO path to any label (lp output = uniform -> argmax = class 0)
        uniform = ((P[test_t].max(1).values - P[test_t].min(1).values) < 1e-6).float().mean().item()
        maj = S.cls_metrics(torch.full_like(test_t, int(np.bincount(st.y[st.pool & (st.y >= 0)]).argmax())),
                            y_t[test_t], C, pos)
        out.append(dict(t=t, n=n_t, n_lab=int(lab_idx.numel()), n_test=int(test_t.numel()), uniform_frac=uniform,
                        **{f"lp_{k}": v for k, v in m.items()}, majority_acc=maj["acc"]))
        print(f"  [{ds} {label_mode}] t={t:3d} labels={out[-1]['n_lab']:6d} test={out[-1]['n_test']:6d} "
              f"lp acc={100 * m['acc']:.2f} macroF1={100 * m['f1_macro']:.2f}"
              + (f" F1pos={100 * m['f1_pos']:.2f}" if pos is not None else "") + f"  no-path={100 * uniform:.1f}%")
    avg = {k: float(np.mean([r[k] for r in out])) for k in out[0] if k.startswith("lp_")} if out else {}
    return dict(dataset=ds, label_mode=label_mode, seed=seed, T=T, final=out[-1] if out else None,
                mean_over_eval_steps=avg, steps=out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--datasets", nargs="+", default=["cora", "citeseer", "pubmed", "elliptic"])
    p.add_argument("--label_modes", nargs="+", default=["scarce", "all"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1])
    p.add_argument("--data", default=os.path.join(os.path.expanduser("~"), "egc_data"))
    p.add_argument("--elliptic_pyg", default=None, help="folder with processed/data.pt (instead of the CSVs)")
    p.add_argument("--extra", default="", help="extra stream_egc flags, e.g. '--arrival strat_temporal'")
    p.add_argument("--out", default="lp_baseline.json")
    a = p.parse_args()
    if a.elliptic_pyg:
        S.load_elliptic = lambda path, unl="context": elliptic_from_pyg(a.elliptic_pyg, unl)
    res = []
    for ds in a.datasets:
        for lm in a.label_modes:
            for s in a.seeds:
                res.append(run_one(ds, lm, s, a.data, a.extra.split()))
                json.dump(res, open(a.out, "w"), indent=1)
    print("\nfinal step:")
    for r in res:
        f = r["final"]
        print(f"{r['dataset']:16s} {r['label_mode']:7s} s{r['seed']}  t={f['t']}  labels={f['n_lab']}  "
              f"lp acc={100 * f['lp_acc']:.2f}  macroF1={100 * f['lp_f1_macro']:.2f}"
              + (f"  F1pos={100 * f['lp_f1_pos']:.2f}" if 'lp_f1_pos' in f else "")
              + f"  majority acc={100 * f['majority_acc']:.2f}  no-path={100 * f['uniform_frac']:.1f}%")


if __name__ == "__main__":
    main()
