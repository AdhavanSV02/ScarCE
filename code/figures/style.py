import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# one palette for every figure of the three reports
C = dict(
    ours="#1F4E79",      # evolving condensed graph / proposed
    full="#C55A11",      # full graph
    scratch="#5B9BD5",   # condensed rebuilt from scratch
    frozen="#9E9E9E",    # frozen models
    frozen2="#616161",
    good="#2E7D32",
    bad="#B71C1C",
    accent="#7B1FA2",
    light="#DCE6F1",
    grid="#E6E6E6",
    ink="#222222",
    muted="#757575",
)
EXPERT_C = dict(lp="#2E7D32", ls="#7B1FA2", cond_gcn="#B71C1C", cond_proto="#F9A825", ensemble="#1F4E79",
                self_training="#616161", oracle="#C55A11", fuse="#00838F")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["cmr10", "DejaVu Serif"],
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": False,
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "axes.grid": True,
    "grid.color": C["grid"],
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.03,
    "pdf.fonttype": 42,
})

TEXTW = 6.3   # inches, text width of the IISER template (A4, 1.25in + 1in margins)


def save(fig, name, outdir="figs"):
    import os
    os.makedirs(outdir, exist_ok=True)
    fig.savefig(f"{outdir}/{name}.pdf")
    fig.savefig(f"{outdir}/{name}.png", dpi=200)
    plt.close(fig)
