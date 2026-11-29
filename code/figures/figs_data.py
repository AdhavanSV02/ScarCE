"""data figures for the three dissertation drafts (all numbers read from the run files)."""
import glob
import json
import os

import numpy as np
from matplotlib.lines import Line2D

from style import C, EXPERT_C, TEXTW, plt, save

# results/baselines_seed1 of this repository (run folders use short names: arxiv_bl1_s1, reddit_bl3_s1, ...)
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "results", "baselines_seed1")
RH = R
SHORT = {"ogbn-arxiv-real": "arxiv", "ogbn-products": "products", "reddit": "reddit", "tmall": "tmall"}
DS = [("ogbn-arxiv-real", "ogbn-arxiv-real", "1%"), ("reddit", "Reddit", "0.1%"),
      ("ogbn-products", "ogbn-products", "0.1%"), ("tmall", "Tmall", "1%")]


def steps(path):
    return [json.loads(l) for l in open(path)]


def bl1(ds):
    f = glob.glob(f"{R}/bl1/{SHORT[ds]}_bl1*/steps*.jsonl")[0]
    return [r for r in steps(f) if r.get("evaluated")]


# ---------------------------------------------------------------- B1: accuracy over the stream
def fig_b1_curves():
    fig, axs = plt.subplots(2, 2, figsize=(TEXTW, 4.4))
    models = [("full", "Full graph (retrained)", C["full"], "-", 1.6),
              ("evo", "Evolving condensed (ours)", C["ours"], "-", 1.8),
              ("scratch", "Condensed, rebuilt each step", C["scratch"], "--", 1.2),
              ("frozen_full", "Full graph, frozen at $t{=}1$", C["frozen"], ":", 1.3),
              ("frozen_cond", "Condensed, frozen at $t{=}1$", C["frozen2"], "-.", 1.1)]
    for ax, (ds, name, r) in zip(axs.flat, DS):
        rows = bl1(ds)
        t = np.array([x["t"] for x in rows])
        tw = max([x["t"] for x in rows if x.get("warmup")] + [0])
        ax.axvspan(0, tw + 0.5, color=C["light"], lw=0, zorder=0)
        for key, lab, col, ls, lw in models:
            y = np.array([100 * x[f"{key}_unlab_acc"] for x in rows])
            ax.plot(t, y, ls, color=col, lw=lw, label=lab, zorder=3 if key == "evo" else 2)
        ax.set_title(f"{name}  (budget $r$ = {r})", loc="left")
        ax.set_xlim(0, t.max() + 1)
        ax.set_ylim(0, 100 if ds == "reddit" else (70 if ds != "tmall" else 40))
        if ds == "tmall":
            ax.axhline(20, color=C["muted"], lw=0.8, ls=(0, (2, 2)))
            ax.text(t.max(), 21, "chance (5 classes)", ha="right", va="bottom", fontsize=7, color=C["muted"])
        ax.text(tw / 2 + 0.5, ax.get_ylim()[1] * 0.96, "warm-up", ha="center", va="top", fontsize=7, color=C["muted"])
        ax.set_xlabel("stream step $t$")
        ax.set_ylabel("accuracy on unlabelled nodes (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout(h_pad=1.2)
    save(fig, "fig_b1_curves")


# ---------------------------------------------------------------- B1: summary bars + fidelity
def fig_b1_summary():
    # values of Table 5.3 (unlabelled nodes, mean after the warm-up, seed 1) and of Table 5.10 (r = 2.5%)
    names = ["ogbn-arxiv-real", "Reddit", "ogbn-products", "Tmall"]
    V = {"full": [54.9, 91.6, 55.8, 26.4], "evo": [53.9, 90.0, 50.9, 25.9], "evo25": [55.0, 92.4, 53.3, 25.4],
         "scratch": [53.9, 89.9, 50.6, 25.9], "frozen_full": [9.0, 24.8, 15.2, 26.7], "frozen_cond": [7.8, 33.7, 13.1, 27.2]}
    fid = [73.5, 92.7, 67.8, 70.1]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(TEXTW, 2.7), gridspec_kw=dict(width_ratios=[2.1, 1]))
    keys = [("full", "Full graph", C["full"], None), ("evo", "Evolving condensed", C["ours"], None),
            ("evo25", "Evolving condensed, r = 2.5%", C["ours"], "////"),
            ("scratch", "Rebuilt from scratch", C["scratch"], None), ("frozen_full", "Frozen full", C["frozen"], None),
            ("frozen_cond", "Frozen condensed", C["frozen2"], None)]
    x = np.arange(len(names))
    w = 0.135
    for i, (k, lab, col, hatch) in enumerate(keys):
        if hatch:
            a1.bar(x + (i - 2.5) * w, V[k], w, facecolor="#FDFDFB", edgecolor=col, hatch=hatch, lw=0.6, label=lab)
        else:
            a1.bar(x + (i - 2.5) * w, V[k], w, color=col, label=lab, edgecolor="white", lw=0.3)
    a1.set_xticks(x, names, fontsize=7.5)
    a1.set_ylabel("mean accuracy after warm-up (%)")
    a1.set_ylim(0, 100)
    a1.grid(axis="x", visible=False)
    fig.legend(*a1.get_legend_handles_labels(), ncol=3, loc="upper center", fontsize=6.5, bbox_to_anchor=(0.5, 1.12))
    a1.set_title("(a) accuracy of the models", loc="left")
    rel = [100 * e / f for e, f in zip(V["evo"], V["full"])]
    rel25 = [100 * e / f for e, f in zip(V["evo25"], V["full"])]
    h = 0.26
    a2.barh(x - h, fid, h, color=C["scratch"], label="prediction agreement")
    a2.barh(x, rel, h, color=C["ours"], label="accuracy retention")
    a2.barh(x + h, rel25, h, facecolor="#FDFDFB", edgecolor=C["ours"], hatch="////", lw=0.6,
            label="accuracy retention, r = 2.5%")
    for i in range(len(names)):
        a2.text(fid[i] + 1, i - h, f"{fid[i]:.0f}", va="center", fontsize=6.5)
        a2.text(rel[i] + 1, i, f"{rel[i]:.0f}", va="center", fontsize=6.5)
        a2.text(rel25[i] + 1, i + h, f"{rel25[i]:.0f}", va="center", fontsize=6.5)
    a2.set_yticks(x, names, fontsize=7.5)
    a2.invert_yaxis()
    a2.set_xlim(0, 118)
    a2.set_xlabel("% of the full-graph GCN")
    a2.grid(axis="y", visible=False)
    a2.legend(loc="upper center", bbox_to_anchor=(0.4, -0.25), fontsize=6.3, ncol=1)
    a2.set_title("(b) evolving vs full graph", loc="left")
    fig.tight_layout()
    save(fig, "fig_b1_summary")


# ---------------------------------------------------------------- efficiency
def fig_efficiency():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(TEXTW, 2.45), gridspec_kw=dict(width_ratios=[1.35, 1, 1]))
    for (ds, name, _), mkr in zip(DS[:3], ["o", "s", "^"]):
        rows = bl1(ds)
        t = [x["t"] for x in rows]
        ev = dict(markevery=max(1, len(t) // 6), marker=mkr, markersize=3)
        a1.plot(t, [x["time_full_total"] for x in rows], color=C["full"], lw=1.1, **ev)
        a1.plot(t, [x["time_evo_total"] for x in rows], color=C["ours"], lw=1.1, **ev)
    a1.annotate("CPU fallback", xy=(100, 6202), xytext=(55, 9000), fontsize=6, color=C["muted"],
                arrowprops=dict(arrowstyle="-", color=C["muted"], lw=0.6))
    a1.set_yscale("log")
    a1.set_xlabel("stream step $t$")
    a1.set_ylabel("seconds per step (log)")
    a1.set_xlim(0, 104)
    a1.set_title("(a) time per step", loc="left")
    fig.legend([Line2D([], [], color=C["full"]), Line2D([], [], color=C["ours"]),
               Line2D([], [], color="k", marker="o", lw=0, ms=3), Line2D([], [], color="k", marker="s", lw=0, ms=3),
               Line2D([], [], color="k", marker="^", lw=0, ms=3)],
              ["full graph", "evolving condensed", "arxiv-real", "Reddit", "products"],
              loc="lower center", fontsize=6.5, ncol=5, bbox_to_anchor=(0.5, -0.08), columnspacing=1.0)
    names, sp, cum_f, cum_e, st_f, st_e = [], [], [], [], [], []
    for ds, name, _ in DS:
        s = json.load(open(glob.glob(f"{R}/bl1/{SHORT[ds]}_bl1*/summary*.json")[0]))
        m = s["after_warmup_mean"]
        names.append(name.replace("ogbn-", ""))
        sp.append(m["time_full_total"] / m["time_evo_total"])
        cum_f.append(s["cumulative"]["full"])
        cum_e.append(s["cumulative"]["evo"])
        last = bl1(ds)[-1]
        st_f.append(last["storage_full_mb"])
        st_e.append(last["storage_evo_mb"])
    x = np.arange(len(names))
    a2.bar(x - 0.2, cum_f, 0.4, color=C["full"], label="full graph")
    a2.bar(x + 0.2, cum_e, 0.4, color=C["ours"], label="evolving condensed")
    for i in range(len(x)):
        a2.text(i, cum_f[i] * 1.25, f"{cum_f[i] / cum_e[i]:.0f}$\\times$", ha="center", fontsize=7)
    a2.set_yscale("log")
    a2.set_xticks(x, names, rotation=25, ha="right")
    a2.set_ylabel("cumulative seconds (log)")
    a2.set_ylim(20, 1e5)
    a2.grid(axis="x", visible=False)
    a2.set_title("(b) whole stream", loc="left")
    a3.bar(x - 0.2, st_f, 0.4, color=C["full"])
    a3.bar(x + 0.2, st_e, 0.4, color=C["ours"])
    for i in range(len(x)):
        a3.text(i, st_f[i] * 1.3, f"{st_f[i] / st_e[i]:.0f}$\\times$", ha="center", fontsize=7)
    a3.set_yscale("log")
    a3.set_ylim(0.1, 2e4)
    a3.set_xticks(x, names, rotation=25, ha="right")
    a3.set_ylabel("MB at the last step (log)")
    a3.grid(axis="x", visible=False)
    a3.set_title("(c) storage", loc="left")
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_efficiency")
    return dict(zip(names, sp))


# ---------------------------------------------------------------- warm-up tuning grid
def fig_tuning():
    d = json.load(open(f"{R}/tuned_presets.json"))
    keys = [("ogbn-arxiv-real|per_period|s1|raw", "ogbn-arxiv-real"), ("reddit|per_period|s1|raw", "Reddit"),
            ("ogbn-products|per_period|s1|raw", "ogbn-products"), ("tmall|per_period|s1|fuse", "Tmall (FUSE)")]
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 2.15))
    G, A, B = [0.3, 0.6, 0.9], [0.1, 0.5, 0.9], [0.0, 0.5, 0.9]
    for ax, (k, name) in zip(axs, keys):
        kk = [x for x in d if x.startswith(k)][0]
        grid = d[kk]["grid"]
        M = np.zeros((3, 9))
        for g in grid:
            M[A.index(g["alpha"]), G.index(g["gamma"]) * 3 + B.index(g["beta"])] = 100 * g["score"]
        im = ax.imshow(M, cmap="Blues", aspect="auto")
        best = np.unravel_index(M.argmax(), M.shape)
        ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1, fill=False, ec=C["full"], lw=1.4))
        ax.set_xticks(range(9), [f"{b:g}" for _ in G for b in B], fontsize=6)
        for j, gv in enumerate(G):
            ax.text(j * 3 + 1, 3.05, f"$\\gamma$={gv}", ha="center", va="top", fontsize=6.5)
            if j:
                ax.axvline(j * 3 - 0.5, color="white", lw=1.5)
        ax.set_yticks(range(3), [f"{a:g}" for a in A] if ax is axs[0] else [])
        ax.grid(False)
        ax.set_title(f"{name}\nbest {M.max():.1f}%, worst {M.min():.1f}%", fontsize=8)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_ylabel(r"$\alpha$ (1-hop)")
    fig.text(0.5, -0.1, r"$\beta$ (2-hop) within each $\gamma$ (self) block", ha="center", fontsize=8)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_tuning")


# ---------------------------------------------------------------- B2
def fig_b2():
    data = {"ogbn-arxiv-real": dict(raw=(54.0, 54.9), deepwalk=(48.5, 50.4), fuse=(34.4, 36.3), fastrp=(25.9, 29.5),
                                    degree=(21.1, 22.1), lp=46.1),
            "Reddit": dict(raw=(90.0, 91.6), deepwalk=(91.6, 91.4), fuse=(86.8, 88.5), fastrp=(89.3, 89.8),
                           degree=(26.2, 54.2), lp=87.6),
            # products: condensed graph only (no full-graph GCN); DeepWalk reduced to 4 walks of length 10
            "ogbn-products": dict(raw=(50.8, None), deepwalk=(60.4, None), fuse=(36.6, None), fastrp=(27.8, None),
                                  degree=(14.4, None), lp=56.7)}
    r25 = {"ogbn-arxiv-real": dict(raw=55.0, deepwalk=51.1, fuse=35.1, fastrp=28.2, degree=20.3),
           "Reddit": dict(raw=92.4, deepwalk=91.6, fuse=88.1, fastrp=89.3, degree=42.2),
           "ogbn-products": dict(raw=53.3, deepwalk=62.8, fuse=38.3, fastrp=32.8, degree=11.6)}
    cost = {"ogbn-arxiv-real": dict(raw=92, deepwalk=636, fuse=140, fastrp=95, degree=91),
            "Reddit": dict(raw=71, deepwalk=967, fuse=141, fastrp=47, degree=36)}
    cost_step_products = dict(raw=16.8, deepwalk=125, fuse=50.7, fastrp=16.3, degree=2.5)
    labels = dict(raw="raw features\n(reference)", deepwalk="DeepWalk", fuse="FUSE", fastrp="FastRP", degree="degree")
    srcs = ["raw", "deepwalk", "fuse", "fastrp", "degree"]
    fig = plt.figure(figsize=(TEXTW, 5.0))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95], hspace=0.55, wspace=0.9, top=0.86)
    bar_axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])]
    for k, (ax, (ds, d)) in enumerate(zip(bar_axes, data.items())):
        y = np.arange(len(srcs))
        cond = [d[s][0] for s in srcs]
        full = [d[s][1] for s in srcs]
        cols = [C["muted"] if s == "raw" else (C["accent"] if s == "fuse" else C["ours"]) for s in srcs]
        ax.barh(y, cond, 0.6, color=cols, alpha=0.9)
        fy = [i for i, v in enumerate(full) if v is not None]
        if fy:
            ax.scatter([full[i] for i in fy], fy, marker="|", s=120, color=C["full"], zorder=4, lw=1.6)
        ax.scatter([r25[ds][s_] for s_ in srcs], y - 0.34, marker="D", s=22, facecolor="#F9A825", edgecolor=C["ink"], lw=0.6,
                   zorder=5)
        ax.axvline(d["lp"], color=EXPERT_C["lp"], ls="--", lw=1)
        right = d["lp"] > 70
        ax.text(d["lp"] + (-1.5 if right else 1.5), -0.62, f"label propagation {d['lp']}", color=EXPERT_C["lp"],
                fontsize=6.2, ha="right" if right else "left", va="center")
        for i, v in enumerate(cond):
            star = "*" if (ds == "ogbn-products" and srcs[i] == "deepwalk") else ""
            ax.text(v - 1, i, f"{v:.1f}{star}", ha="right", va="center", fontsize=6.5, color="white")
        ax.set_yticks(y, [labels[s] for s in srcs] if k == 0 else [])
        ax.set_xlim(0, 100)
        ax.set_ylim(len(srcs) - 0.5, -0.9)
        ax.set_xlabel("accuracy (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(("(a) " if k == 0 else "(b) " if k == 1 else "(c) ") + ds + (" (cond. only)" if ds == "ogbn-products" else ""),
                     loc="left", fontsize=8.2)
    mk = dict(raw="o", deepwalk="s", fuse="D", fastrp="^", degree="v")
    ax = fig.add_subplot(gs[1, 0:3])
    for ds, col in [("ogbn-arxiv-real", C["ours"]), ("Reddit", C["full"])]:
        for s in mk:
            ax.scatter(cost[ds][s], data[ds][s][0], marker=mk[s], color=col, s=28, edgecolor="white", lw=0.4, zorder=3)
    ax.set_xscale("log")
    ax.set_xlabel("cumulative seconds over the stream")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("(d) cost vs accuracy: arxiv, Reddit", loc="left", fontsize=8.2)
    ax.set_ylim(0, 100)
    ax2 = fig.add_subplot(gs[1, 3:6])
    for s in mk:
        ax2.scatter(cost_step_products[s], data["ogbn-products"][s][0], marker=mk[s], color=EXPERT_C["oracle"] if False else "#2E7D32",
                    s=28, edgecolor="white", lw=0.4, zorder=3)
    ax2.set_xscale("log")
    ax2.set_xlabel("seconds per step")
    ax2.set_ylabel("accuracy (%)")
    ax2.set_ylim(0, 100)
    ax2.set_title("(e) cost vs accuracy: products", loc="left", fontsize=8.2)
    hs = [Line2D([], [], marker=mk[s], lw=0, color="k", markersize=4.5) for s in mk]
    hs += [Line2D([], [], marker="o", lw=0, color=C["ours"]), Line2D([], [], marker="o", lw=0, color=C["full"]),
           Line2D([], [], marker="o", lw=0, color="#2E7D32")]
    ax2.legend(hs, ["raw", "DeepWalk", "FUSE", "FastRP", "degree", "arxiv", "Reddit", "products"],
               loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.2, handletextpad=0.2, borderaxespad=0.1)
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=C["ours"]), plt.Rectangle((0, 0), 1, 1, color=C["accent"]),
                plt.Rectangle((0, 0), 1, 1, color=C["muted"]),
                Line2D([], [], color=C["full"], marker="|", lw=0, markersize=9, mew=1.6),
                Line2D([], [], marker="D", lw=0, markerfacecolor="#F9A825", markeredgecolor=C["ink"], markersize=5),
                Line2D([], [], color=EXPERT_C["lp"], ls="--")],
               ["condensed graph", "condensed graph, FUSE", "condensed graph, raw", "full graph, same features",
                "condensed graph, r = 2.5%", "label propagation (no features)"],
               loc="lower center", ncol=3, fontsize=6.3, bbox_to_anchor=(0.5, 0.905))
    save(fig, "fig_b2")


# ---------------------------------------------------------------- B3: chains
B3 = {"ogbn-arxiv-real": dict(none=(54.0, 54.9, None, None), ensemble=(56.9, 59.0, 90.5, 19.0),
                              ls=(56.1, None, 83.9, 17.0), cond_gcn=(55.2, None, 87.2, 5.5),
                              cond_proto=(54.7, None, 80.9, 8.7), lp=(54.0, None, 65.3, 1.8),
                              self_training=(52.9, 52.5, 56.1, 18.7), oracle=(59.3, 62.7, 100, 19.0)),
      "Reddit": dict(none=(90.0, 91.6, None, None), ensemble=(89.5, 90.8, 91.5, 89.9), ls=(89.6, None, 93.4, 84.0),
                     cond_gcn=(61.1, None, 62.2, 31.0), cond_proto=(84.3, None, 89.2, 16.1),
                     lp=(90.2, None, 93.1, 87.1), self_training=(90.0, 91.2, 90.2, 67.4),
                     oracle=(90.9, 94.7, 100, 89.9))}
B3_BUDGET = {  # condensed graph at r = 2.5% and 5% (no self-training: condensed-graph-only runs)
    "ogbn-arxiv-real": dict(none=(55.0, 55.0), ensemble=(57.9, 58.9), ls=(56.7, 56.7), cond_gcn=(57.9, 58.6),
                            cond_proto=(54.8, 55.7), lp=(54.8, 54.9), oracle=(60.0, 61.0)),
    "Reddit": dict(none=(92.4, 92.4), ensemble=(91.3, 91.5), ls=(91.4, 91.6), cond_gcn=(73.7, 79.8),
                   cond_proto=(84.8, 83.9), lp=(90.4, 90.5), oracle=(93.3, 93.7))}
CH_LABEL = dict(none="no pseudo-labels", ensemble="expert ensemble (ours)", ls="LaplacianShot alone",
                cond_gcn="cond.-graph GCN alone", cond_proto="cond.-graph prototypes alone", lp="label propagation alone",
                self_training="self-training", oracle="oracle (true labels)")


def fig_b3_chains():
    order = ["none", "ensemble", "ls", "cond_gcn", "cond_proto", "lp", "self_training", "oracle"]
    fig, axs = plt.subplots(1, 2, figsize=(TEXTW, 2.9), gridspec_kw=dict(width_ratios=[1, 1]))
    for ax, (ds, d), lim in zip(axs, B3.items(), [(50, 64), (55, 97)]):
        y = np.arange(len(order))
        base = d["none"][0]
        ax.axvline(base, color=C["muted"], ls="--", lw=0.9)
        for i, ch in enumerate(order):
            c, f, p, cov = d[ch]
            col = EXPERT_C.get(ch, C["muted"])
            if ch == "none":
                col = C["muted"]
            ax.scatter(c, i, s=46, color=col, zorder=4, edgecolor="white", lw=0.5)
            if f is not None:
                ax.scatter(f, i, s=40, facecolor="none", edgecolor=col, lw=1.3, zorder=4)
                ax.plot([c, f], [i, i], color=col, lw=0.8, alpha=0.6)
            if ch in B3_BUDGET[ds]:
                b25, b5 = B3_BUDGET[ds][ch]
                ax.scatter(b25, i - 0.3, marker="^", s=22, facecolor="#FDFDFB", edgecolor=col, lw=0.9, zorder=5)
                ax.scatter(b5, i + 0.3, marker="s", s=16, facecolor=col, edgecolor="white", lw=0.4, zorder=5)
            ax.text(min(c, f or 99) - (0.4 if ds != "Reddit" else 1.6), i, f"{c:.1f}", ha="right", va="center",
                    fontsize=6.8)
        ax.set_yticks(y, [CH_LABEL[o] for o in order] if ax is axs[0] else [])
        ax.invert_yaxis()
        ax.set_xlim(*lim)
        ax.set_xlabel("accuracy (%)")
        ax.grid(axis="y", visible=False)
        ax.set_title(ds, loc="left")
    axs[1].legend([Line2D([], [], marker="o", lw=0, color=C["ink"]),
                   Line2D([], [], marker="o", lw=0, markerfacecolor="none", color=C["ink"]),
                   Line2D([], [], marker="^", lw=0, markerfacecolor="#FDFDFB", color=C["ink"], markersize=5),
                   Line2D([], [], marker="s", lw=0, color=C["ink"], markersize=4)],
                  ["condensed graph", "full graph", "condensed, r = 2.5%", "condensed, r = 5%"], loc="lower left",
                  fontsize=6.3)
    fig.tight_layout(w_pad=0.4)
    save(fig, "fig_b3_chains")


def b3_steps(ds):
    if ds == "reddit":
        f = glob.glob(f"{R}/bl3/reddit_bl3*/steps*.jsonl")[0]
    else:
        f = glob.glob(f"{RH}/bl3/arxiv_bl3*/steps*.jsonl")[0]
    return steps(f)


def fig_b3_precision():
    fig, axs = plt.subplots(2, 2, figsize=(TEXTW, 4.0), sharex=True)
    for j, (ds, name) in enumerate([("ogbn-arxiv-real", "ogbn-arxiv-real"), ("reddit", "Reddit")]):
        rows = b3_steps(ds)
        t = [r["t"] for r in rows]
        for e in ["ensemble", "lp", "ls", "cond_gcn", "cond_proto", "self_training"]:
            p = [100 * r[f"{e}_pl_prec"] if r.get(f"{e}_pl_prec") is not None else np.nan for r in rows]
            cv = [100 * r[f"{e}_pl_cov"] if r.get(f"{e}_pl_cov") is not None else np.nan for r in rows]
            lw = 2 if e == "ensemble" else 1.1
            axs[0, j].plot(t, p, color=EXPERT_C[e], lw=lw, label=CH_LABEL[e].replace(" alone", ""))
            axs[1, j].plot(t, cv, color=EXPERT_C[e], lw=lw)
        axs[0, j].set_title(name, loc="left")
        axs[0, j].set_ylim(0, 102)
        axs[1, j].set_xlabel("stream step $t$")
    axs[0, 0].set_ylabel("pseudo-label precision (%)")
    axs[1, 0].set_ylabel("coverage of unlabelled nodes (%)")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig_b3_precision")


def fig_b3_weights():
    fig, axs = plt.subplots(1, 2, figsize=(TEXTW, 2.3), sharey=True)
    for ax, (ds, name) in zip(axs, [("ogbn-arxiv-real", "ogbn-arxiv-real"), ("reddit", "Reddit")]):
        rows = [r for r in b3_steps(ds) if r.get("ensemble_weights")]
        t = [r["t"] for r in rows]
        W = rows[0]["ensemble_weights"]
        names = list(W) if isinstance(W, dict) else ["lp", "ls", "cond_gcn", "cond_proto"]
        Y = np.array([[r["ensemble_weights"][n] if isinstance(r["ensemble_weights"], dict) else r["ensemble_weights"][i]
                       for i, n in enumerate(names)] for r in rows]).T
        ax.stackplot(t, Y, colors=[EXPERT_C[n] for n in names], labels=[CH_LABEL[n].replace(" alone", "") for n in names],
                     alpha=0.85, lw=0)
        ax.set_xlim(t[0], t[-1])
        ax.set_ylim(0, 1)
        ax.set_title(name, loc="left")
        ax.set_xlabel("stream step $t$")
        ax.grid(False)
    axs[0].set_ylabel("hedge weight")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig_b3_weights")
    return names


# ---------------------------------------------------------------- preliminary study (9 settings)
def fig_prelim():
    D = {  # (condensed, full) at the final step, GECC-based streaming pipeline, seed 1
        "Cora": {"raw\nall": (87.8, 90.0), "raw\nscarce": (85.1, 86.7), "raw\n+PL": (86.3, 86.7),
                 "FUSE\nscarce": (76.7, 77.4), "both\n+PL": (84.0, 84.2)},
        "Citeseer": {"raw\nall": (74.3, 75.8), "raw\nscarce": (72.8, 73.2), "raw\n+PL": (73.2, 73.2),
                     "FUSE\nscarce": (55.0, 53.7), "both\n+PL": (69.5, 70.6)},
        "DBLP": {"raw\nall": (60.2, 75.3), "raw\nscarce": (49.7, 54.3), "raw\n+PL": (51.7, 54.3),
                 "FUSE\nscarce": (51.1, 53.9), "both\n+PL": (53.8, 55.6)},
        "Elliptic\n(illicit F1)": {"raw\nall": (83.4, 83.5), "raw\nscarce": (41.4, 41.2), "raw\n+PL": (35.4, 41.2),
                                   "FUSE\nscarce": (18.6, 18.4), "both\n+PL": (33.9, 36.9)},
    }
    fig, axs = plt.subplots(1, 4, figsize=(TEXTW, 2.3), sharey=False)
    for ax, (ds, d) in zip(axs, D.items()):
        x = np.arange(len(d))
        c = [v[0] for v in d.values()]
        f = [v[1] for v in d.values()]
        ax.bar(x, f, 0.7, color=C["full"], alpha=0.25, label="full graph")
        ax.bar(x, c, 0.42, color=C["ours"], label="condensed")
        ax.set_xticks(x, list(d), fontsize=5.8)
        ax.set_title(ds, loc="left", fontsize=8.5)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
    axs[0].set_ylabel("test accuracy (%)")
    axs[3].set_ylabel("illicit-class F1 (%)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.3)
    save(fig, "fig_prelim")


if __name__ == "__main__":
    fig_b1_curves()
    fig_b1_summary()
    print(fig_efficiency())
    fig_tuning()
    fig_b2()
    fig_b3_chains()
    fig_b3_precision()
    print(fig_b3_weights())
    fig_prelim()
