"""schematic figures: pipeline, stream illustration, condensation operator, problem setting."""
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle

from style import C, EXPERT_C, TEXTW, plt, save

CLS = ["#1F77B4", "#D62728", "#2CA02C"]


def box(ax, x, y, w, h, title, lines=(), fc="#F4F7FB", ec="#1F4E79", num=None, tsize=8.2, lsize=6.8, lw=1.0,
        dashed=False):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02", fc=fc, ec=ec, lw=lw,
                       ls=(0, (3, 2)) if dashed else "-", zorder=2)
    ax.add_patch(p)
    tx = x + 0.012
    if num is not None:
        ax.add_patch(Circle((x + 0.022, y + h - 0.03), 0.017, fc=ec, ec="none", zorder=4))
        ax.text(x + 0.022, y + h - 0.031, str(num), color="white", ha="center", va="center", fontsize=6.8,
                fontfamily="cmb10", zorder=5)
        tx = x + 0.046
    ax.text(tx, y + h - 0.03, title, ha="left", va="center", fontsize=tsize, fontfamily="cmb10", color=C["ink"], zorder=5)
    for i, l in enumerate(lines):
        ax.text(x + 0.014, y + h - 0.068 - i * 0.034, l, ha="left", va="center", fontsize=lsize, color="#333333",
                zorder=5)
    return p


def arrow(ax, p0, p1, col="#444444", lw=1.1, ls="-", rad=0.0, ms=9, z=3):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, color=col, lw=lw, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", zorder=z, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def mini_graph(ax, cx, cy, s, n=11, seed=3, new=3, labelled=(1, 6), scale=1.0):
    rng = np.random.default_rng(seed)
    P = rng.normal(size=(n, 2)) * 0.32 * s
    P[:, 0] *= 2.2
    P[:, 1] = np.clip(P[:, 1], -0.5 * s, 0.5 * s)
    P += [cx, cy]
    E = [(i, j) for i in range(n) for j in range(i + 1, n) if np.linalg.norm(P[i] - P[j]) < 0.55 * s]
    for i, j in E:
        nw = i >= n - new or j >= n - new
        ax.plot(*zip(P[i], P[j]), color="#E07B39" if nw else "#9AA5B1", lw=0.6, zorder=3, ls="-")
    for i in range(n):
        col = CLS[i % 3] if i in labelled else ("#FCE4D6" if i >= n - new else "#D9DEE5")
        ec = "#E07B39" if i >= n - new else "#6B7785"
        ax.add_patch(Circle(P[i], 0.0075 * scale, fc=col, ec=ec, lw=0.6, zorder=4))
    return P


def fig_pipeline():
    fig = plt.figure(figsize=(TEXTW, 3.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.axis("off")
    H = 0.2
    yT, yB = 0.37, 0.095
    W = 0.232
    xs = [0.008, 0.257, 0.506, 0.755]
    # top row
    box(ax, xs[0], yT, W, H, "Arrival at step $t$", ["new nodes + edges join $G_{t-1}$", "reveal $k$ labels / class"], num=1)
    Pg = np.array([[0.03, 0.05], [0.07, 0.025], [0.075, 0.07], [0.115, 0.045], [0.15, 0.072], [0.155, 0.02],
                   [0.19, 0.05], [0.115, 0.012]]) + [xs[0] + 0.005, yT]
    Eg = [(0, 1), (0, 2), (1, 3), (2, 3), (3, 4), (3, 5), (4, 6), (5, 6), (1, 7), (5, 7)]
    newn = {6, 7}
    for i, j in Eg:
        ax.plot(*zip(Pg[i], Pg[j]), color="#E07B39" if (i in newn or j in newn) else "#9AA5B1", lw=0.7, zorder=3)
    for i, p_ in enumerate(Pg):
        fc = CLS[0] if i == 2 else (CLS[1] if i == 5 else ("#FCE4D6" if i in newn else "#D9DEE5"))
        ax.add_patch(Circle(p_, 0.0075, fc=fc, ec="#E07B39" if i in newn else "#6B7785", lw=0.6, zorder=4))
    box(ax, xs[1], yT, W, H, "Node features", ["raw $X_t$, or incremental FUSE $F_t$", "(old rows kept frozen)",
                                                 r"$H_t=\gamma Z_t+\alpha\hat A_tZ_t+\beta\hat A_t^2Z_t$"], num=2)
    box(ax, xs[2], yT, W, H, "Expert pool", ["LP (structure)   LS (features)", r"GCN on $\tilde G_{t-1}$",
                                               r"prototypes of $\tilde G_{t-1}$", r"$\to$ class probabilities $P^{(e)}_t$"],
        num=3)
    box(ax, xs[3], yT, W, H, "Prequential hedge", ["score experts on new labels", "BEFORE using them",
                                                     r"$w_e\propto e^{-\eta\bar\ell_e}$, temperature, $\tau_t$"], num=4)
    # hedge weight mini bars (arxiv, final step)
    wv = [0.14, 0.05, 0.78, 0.03]
    nm = ["lp", "ls", "cond_gcn", "cond_proto"]
    for i, (v, n_) in enumerate(zip(wv, nm)):
        ax.add_patch(plt.Rectangle((xs[3] + 0.025 + i * 0.03, yT + 0.014), 0.022, 0.03 * v / 0.78,
                                   fc=EXPERT_C[n_], ec="none", zorder=4))
    ax.text(xs[3] + 0.15, yT + 0.03, "hedge weights\n(arxiv, $t$=100)", fontsize=5.3, ha="left", va="center", color="#555")
    # bottom row (right to left)
    box(ax, xs[3], yB, W, H, "Pseudo-labels", [r"$P_t=\mathrm{softmax}(\log\Sigma_e w_eP^{(e)}_t/T)$",
                                                 r"memberships $\Omega_{vc}$: labels $\times w_{lab}$,",
                                                 r"confident ($\geq\tau_t$) nodes soft", r"class budgets $m_{t,c}$, $\Sigma_c m_{t,c}=rn_t$"],
        num=5)
    box(ax, xs[2], yB, W, H, "Evolving condensation", ["label-weighted balanced", "clustering per class,",
                                                         r"warm start from $\tilde G_{t-1}$", r"$\to\tilde G_t$ ($m_t$ centroids)"],
        num=6, fc="#E8F0F8", ec=C["ours"], lw=1.5, tsize=7.5)
    box(ax, xs[1], yB, W, H, r"GCN on $\tilde G_t$", ["train on centroids only", "(identity adjacency)",
                                                        r"predict every node of $G_t$", r"with $(\hat A_t, Z_t)$"], num=7)
    box(ax, xs[0], yB, W, H, "Output", [r"labels for all nodes of $G_t$", r"$\tilde G_t$ kept for $t+1$",
                                         "cost $\\ll$ full-graph GCN", "storage $\\approx$ 1 MB"], num=8, fc="#FFF6EE",
        ec=C["full"])
    # arrows
    ym = yT + H / 2
    for i in range(3):
        arrow(ax, (xs[i] + W + 0.004, ym), (xs[i + 1] - 0.005, ym))
    arrow(ax, (xs[3] + W / 2, yT - 0.005), (xs[3] + W / 2, yB + H + 0.006))
    yb = yB + H / 2
    for i in [3, 2, 1]:
        arrow(ax, (xs[i] - 0.004, yb), (xs[i - 1] + W + 0.005, yb))
    # feedback loop: condensed graph re-enters the expert pool at t+1
    arrow(ax, (xs[2] + W * 0.75, yB + H + 0.005), (xs[2] + W * 0.75, yT - 0.006), col=C["ours"], ls=(0, (3, 2)), lw=1.2)
    ax.text(xs[2] + W * 0.78, (yB + H + yT) / 2, r"$\tilde G_t$, GCN$_t$ become" + "\nexperts at $t+1$", fontsize=6,
            color=C["ours"], va="center")
    # warm-up tuning
    p = box(ax, xs[1] - 0.03, 0.014, 0.65, 0.038, "", [], fc="white", ec=C["muted"], dashed=True)
    ax.text(xs[1] - 0.018, 0.033, r"once, at the end of the warm-up ($t_w=0.2T$): tune $(\gamma,\alpha,\beta)$ on a 27-point grid "
            "with validation nodes only", fontsize=6.2, va="center", color="#444")
    arrow(ax, (xs[2] + W * 0.4, 0.056), (xs[2] + W * 0.4, yB - 0.006), col=C["muted"], ls=(0, (3, 2)), lw=0.9, ms=7)
    save(fig, "fig_pipeline")


def toy_points(seed=0, n=60):
    rng = np.random.default_rng(seed)
    mus = np.array([[-1.2, 0.6], [1.1, 0.9], [0.1, -1.0]])
    y = rng.integers(0, 3, n)
    X = mus[y] + rng.normal(scale=0.45, size=(n, 2))
    return X, y


def fig_stream():
    fig, axs = plt.subplots(2, 3, figsize=(TEXTW, 3.6), gridspec_kw=dict(height_ratios=[1.15, 1]))
    rng = np.random.default_rng(7)
    N = 54
    mus = np.array([[-1.1, 0.5], [1.1, 0.8], [0.0, -0.95]])
    y = rng.integers(0, 3, N)
    P = mus[y] + rng.normal(scale=0.42, size=(N, 2))
    arrive = np.sort(rng.integers(1, 4, N))
    rng.shuffle(arrive)
    E = [(i, j) for i in range(N) for j in range(i + 1, N)
         if np.linalg.norm(P[i] - P[j]) < (0.55 if y[i] == y[j] else 0.33)]
    labelled = {}
    prev_cent = None
    for t in range(1, 4):
        ax = axs[0, t - 1]
        Vt = arrive <= t
        for i, j in E:
            if Vt[i] and Vt[j]:
                nw = max(arrive[i], arrive[j]) == t and t > 1
                ax.plot(*zip(P[i], P[j]), color="#E07B39" if nw else "#B8C1CC", lw=0.55, zorder=1)
        # reveal one label per class among arrived, not yet labelled
        for c in range(3):
            cand = [i for i in range(N) if Vt[i] and y[i] == c and i not in labelled]
            if cand:
                labelled[rng.choice(cand)] = t
        for i in range(N):
            if not Vt[i]:
                continue
            new = arrive[i] == t and t > 1
            if i in labelled:
                ax.scatter(*P[i], marker="*", s=70, color=CLS[y[i]], edgecolor="k", lw=0.5, zorder=4)
            else:
                ax.scatter(*P[i], s=13, color="#D9DEE5" if not new else "#FCE4D6",
                           edgecolor="#E07B39" if new else "#7A8594", lw=0.5, zorder=3)
        ax.set_title(f"$G_{t}$: {Vt.sum()} nodes, {len(labelled)} labels", fontsize=8.5)
        ax.set_xlim(-2.4, 2.4)
        ax.set_ylim(-2.1, 2.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        # condensed graph below: centroids of (labelled + confident) members per class
        ax2 = axs[1, t - 1]
        m = max(3, int(round(0.16 * Vt.sum())))
        cent, lab, mass = [], [], []
        per = np.bincount(y[Vt], minlength=3)
        alloc = np.maximum(1, np.floor(m * per / per.sum())).astype(int)
        for c in range(3):
            pts = P[Vt & (y == c)]
            k = min(alloc[c], len(pts))
            idx = np.argsort(pts[:, 0])
            for part in np.array_split(idx, k):
                cent.append(pts[part].mean(0))
                lab.append(c)
                mass.append(len(part))
        cent = np.array(cent)
        ax2.scatter(P[Vt, 0], P[Vt, 1], s=4, color="#E3E7EC", zorder=1)
        if prev_cent is not None:
            for pc, pl in zip(*prev_cent):
                d = np.linalg.norm(cent - pc, axis=1) + 99 * (np.array(lab) != pl)
                j = d.argmin()
                ax2.scatter(*pc, s=46, facecolor="none", edgecolor=CLS[pl], lw=0.9, ls=(0, (2, 1.5)), zorder=2)
                arrow(ax2, tuple(pc), tuple(cent[j]), col=CLS[pl], lw=0.7, ms=5)
        for cc, l_, ms in zip(cent, lab, mass):
            ax2.scatter(*cc, s=26 + 14 * ms, color=CLS[l_], edgecolor="k", lw=0.5, zorder=4, alpha=0.95)
        prev_cent = (cent, lab)
        ax2.set_title(r"$\tilde G_{%d}$: %d synthetic nodes" % (t, len(cent)), fontsize=8.5)
        ax2.set_xlim(-2.4, 2.4)
        ax2.set_ylim(-2.1, 2.0)
        ax2.set_xticks([])
        ax2.set_yticks([])
        ax2.grid(False)
        for s in ax2.spines.values():
            s.set_color("#C9D3DE")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], marker="o", lw=0, color="#D9DEE5", mec="#7A8594", ms=5),
          Line2D([], [], marker="o", lw=0, color="#FCE4D6", mec="#E07B39", ms=5),
          Line2D([], [], marker="*", lw=0, color=CLS[0], mec="k", ms=9),
          Line2D([], [], marker="o", lw=0, color=CLS[1], mec="k", ms=7),
          Line2D([], [], marker="o", lw=0, mfc="none", mec=CLS[2], ms=7, ls="none")]
    fig.legend(hs, ["unlabelled node", "newly arrived node / edge", "revealed label (k = 1 per class per step)",
                    "synthetic node (size = mass)", r"previous synthetic node (warm start $\to$)"],
               loc="lower center", ncol=3, fontsize=6.6, bbox_to_anchor=(0.5, -0.07))
    fig.text(0.005, 0.73, "real graph", rotation=90, va="center", fontsize=8, color="#555")
    fig.text(0.005, 0.3, "condensed graph", rotation=90, va="center", fontsize=8, color="#555")
    fig.tight_layout(h_pad=0.6, w_pad=0.4, rect=(0.015, 0.02, 1, 1))
    save(fig, "fig_stream")


def fig_condense():
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(TEXTW, 2.35), gridspec_kw=dict(width_ratios=[1.25, 0.8, 1.05]))
    rng = np.random.default_rng(11)
    X, y = toy_points(3, 110)
    conf = np.clip(rng.beta(4, 2, len(y)), 0, 1)
    lab = np.concatenate([rng.choice(np.nonzero(y == c)[0], 2, replace=False) for c in range(3)])  # 2 labels per class
    tau = 0.62
    for i in range(len(y)):
        if i in lab:
            continue
        if conf[i] >= tau:
            a1.scatter(*X[i], s=12, color=CLS[y[i]], alpha=0.25 + 0.6 * (conf[i] - tau) / (1 - tau), lw=0, zorder=2)
        else:
            a1.scatter(*X[i], s=10, marker="x", color="#9AA5B1", lw=0.6, zorder=1)
    for i in lab:
        a1.scatter(*X[i], marker="*", s=90, color=CLS[y[i]], edgecolor="k", lw=0.5, zorder=7)
    mus = np.array([[-1.2, 0.6], [1.1, 0.9], [0.1, -1.0]])
    for c in range(3):
        pts = X[(y == c) & ((conf >= tau) | np.isin(np.arange(len(y)), lab))]
        k = [3, 2, 2][c]
        idx = np.argsort(pts[:, 0] + 0.3 * pts[:, 1])
        for j, part in enumerate(np.array_split(idx, k)):
            cn = pts[part].mean(0)
            old = cn + rng.normal(scale=0.22, size=2)
            a1.scatter(*old, s=60, facecolor="none", edgecolor=CLS[c], lw=1.0, ls=(0, (2, 1.5)), zorder=3)
            arrow(a1, tuple(old), tuple(cn), col=CLS[c], lw=0.8, ms=6, z=5)
            a1.scatter(*cn, s=70, marker="P", color=CLS[c], edgecolor="k", lw=0.6, zorder=6)
    a1.set_title(r"(a) aggregated space $H_t$, one step", loc="left", fontsize=8.5)
    a1.set_xticks([])
    a1.set_yticks([])
    from matplotlib.lines import Line2D
    a1.legend([Line2D([], [], marker="*", lw=0, color="#555", mec="k", ms=8),
               Line2D([], [], marker="o", lw=0, color="#555", alpha=0.5, ms=4),
               Line2D([], [], marker="x", lw=0, color="#9AA5B1", ms=4),
               Line2D([], [], marker="o", lw=0, mfc="none", mec="#555", ms=6),
               Line2D([], [], marker="P", lw=0, color="#555", mec="k", ms=6)],
              [r"label ($w_{lab}=3$)", r"pseudo-label, $P\geq\tau_t$ (soft)", r"below $\tau_t$: excluded",
               r"centroid of $\tilde G_{t-1}$", r"centroid of $\tilde G_t$"], fontsize=6.2, loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=2, handletextpad=0.2, columnspacing=0.6)
    a1.set_xlim(-2.6, 2.4)
    a1.set_ylim(-2.6, 2.2)
    # budget allocation
    mass = np.array([48.0, 31.0, 26.0])
    m = 7
    share = m * mass / mass.sum()
    n = np.floor(share).astype(int)
    n[np.argmax(share - n)] += m - n.sum()
    a2.bar(range(3), mass / mass.sum(), color=CLS, alpha=0.35, width=0.7, label="class mass share")
    for c in range(3):
        a2.text(c, mass[c] / mass.sum() + 0.02, f"$m_{{t,{c + 1}}}$={n[c]}", ha="center", fontsize=7)
    a2.set_xticks(range(3), ["class 1", "class 2", "class 3"], fontsize=7)
    a2.set_ylim(0, 0.6)
    a2.set_ylabel("share of membership mass", fontsize=7.5)
    a2.set_title(r"(b) budget $m_t=\lfloor r n_t\rfloor$ split", loc="left", fontsize=8.5)
    a2.grid(axis="x", visible=False)
    # downstream
    a3.axis("off")
    a3.set_xlim(0, 1)
    a3.set_ylim(0, 1)
    a3.set_title("(c) train small, predict large", loc="left", fontsize=8.5)
    for k, (cx, cy) in enumerate([(0.08, 0.72), (0.18, 0.82), (0.14, 0.58), (0.26, 0.66), (0.08, 0.42), (0.22, 0.48),
                                  (0.16, 0.30)]):
        a3.add_patch(Circle((cx, cy), 0.035, fc=CLS[[0, 0, 0, 1, 1, 2, 2][k]], ec="k", lw=0.5))
    a3.text(0.17, 0.16, r"$\tilde G_t$ (identity $\tilde A$)", ha="center", fontsize=6.8)
    a3.add_patch(FancyBboxPatch((0.4, 0.45), 0.2, 0.2, boxstyle="round,pad=0.01", fc="#E8F0F8", ec=C["ours"]))
    a3.text(0.5, 0.55, "GCN\n$f_\\theta$", ha="center", va="center", fontsize=7.5)
    arrow(a3, (0.31, 0.55), (0.395, 0.55), lw=1)
    arrow(a3, (0.605, 0.55), (0.7, 0.55), lw=1)
    rng2 = np.random.default_rng(5)
    Q = rng2.uniform([0.72, 0.25], [0.98, 0.85], size=(40, 2))
    for i in range(40):
        for j in range(i + 1, 40):
            if np.linalg.norm(Q[i] - Q[j]) < 0.07:
                a3.plot(*zip(Q[i], Q[j]), color="#B8C1CC", lw=0.4)
    a3.scatter(Q[:, 0], Q[:, 1], s=7, c=[CLS[int(q[1] * 3.4) % 3] for q in Q], alpha=0.7, zorder=3)
    a3.text(0.85, 0.16, r"all nodes of $G_t$ via $(\hat A_t,Z_t)$", ha="center", fontsize=6.8)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig_condense")


def fig_setting():
    """information available at step t and the prequential order (timeline)."""
    fig, ax = plt.subplots(figsize=(TEXTW, 1.55))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.32)
    ax.axis("off")
    steps = ["state kept from step $t-1$", "step $t$ (in this order)", "hidden at step $t$"]
    for i, s in enumerate(steps):
        x0 = 0.03 + i * 0.32
        ax.add_patch(FancyBboxPatch((x0, 0.05), 0.29, 0.22, boxstyle="round,pad=0.005", fc="#F4F7FB" if i != 1 else "#E8F0F8",
                                    ec="#B8C7D9" if i != 1 else C["ours"], lw=0.8 if i != 1 else 1.3))
        ax.text(x0 + 0.145, 0.245, s, ha="center", fontsize=8, fontfamily="cmb10")
    x0 = 0.35
    items = [("1", "experts predict with $L_{t-1}$"), ("2", "reveal $N_t$ ($k$ per class)"),
             ("3", "score experts on $N_t$, update $w$"), ("4", r"$L_t=L_{t-1}\cup N_t$, pseudo-label"),
             ("5", r"update $\tilde G_{t-1}\to\tilde G_t$, train GCN")]
    for j, (n_, txt) in enumerate(items):
        yy = 0.205 - j * 0.033
        ax.add_patch(Circle((x0 + 0.018, yy), 0.011, fc=C["ours"], ec="none"))
        ax.text(x0 + 0.018, yy - 0.001, n_, color="white", ha="center", va="center", fontsize=5.8, fontfamily="cmb10")
        ax.text(x0 + 0.036, yy, txt, fontsize=6.6, va="center")
    ax.text(0.175, 0.15, r"$\tilde G_{t-1}$, GCN$_{t-1}$" + "\n" + r"$L_{t-1}$, hedge buffer", ha="center", va="center",
            fontsize=7, color="#444")
    ax.text(0.815, 0.15, "nodes arriving after $t$\nlabels of validation / test nodes\nlabels not yet revealed", ha="center", va="center",
            fontsize=7, color="#444")
    arrow(ax, (0.322, 0.15), (0.348, 0.15))
    arrow(ax, (0.642, 0.15), (0.668, 0.15))
    save(fig, "fig_setting")


if __name__ == "__main__":
    fig_pipeline()
    fig_stream()
    fig_condense()
    fig_setting()
