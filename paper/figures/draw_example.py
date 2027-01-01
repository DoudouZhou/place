"""Figure 1: the example of the introduction.   first(rivals, placed, out)   with the files of example_groups.py; the first data set is drawn"""

import os

W = os.environ["PLACE_DIR"]
from style import *
import numpy as np, matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from sklearn.metrics import roc_auc_score

ORDER = [
    "MDS",
    "t-SNE",
    "UMAP",
    "PCA",
    "Kernel-spectral",
    "Isomap",
    "LLE",
    "densMAP",
    "MDS (Manhattan)",
    "t-SNE (Manhattan)",
    "UMAP (Manhattan)",
    "PHATE",
    "PaCMAP",
    "Meta-visualization",
    "PLACE",
    None,
]  # the versions with the Manhattan distance stand below those with the Euclidean distance; None: the legend
NAME = {
    "PLACE": "PLACE\n(visual)",
    "Kernel-spectral": "Kernel-\nspectral",
    "Meta-visualization": "Meta-\nvisualization",
    "MDS (Manhattan)": "MDS\n(Manhattan)",
    "t-SNE (Manhattan)": "t-SNE\n(Manhattan)",
    "UMAP (Manhattan)": "UMAP\n(Manhattan)",
}


def first(rivals, placed, out, rep=0):
    apply_figure_style(frame="none", sizes=(9, 8, 7))
    a_, b_ = np.load(rivals), np.load(placed)
    g = a_["g"]
    assert (g == b_["g"]).all()

    def auc(Y, k=10):
        d = cdist(Y, Y)
        np.fill_diagonal(d, np.inf)
        return roc_auc_score(g, g[np.argsort(d, 1)[:, :k]].mean(1))

    fig, ax = plt.subplots(2, 8, figsize=(6.5, 2.45))
    col = ("#2166AC", "#D6604D")
    mk = ("o", "^")
    order = np.random.default_rng(0).permutation(len(g))
    R = {}
    for a, n in zip(ax.ravel(), ORDER):
        if n is None:
            continue
        Y = np.asarray(b_[f"{rep}|{n}"] if n == "PLACE" else a_[f"{rep}|{n}"], float)
        v = R[n] = auc(Y)
        Y = Y - Y.mean(0)
        lo, hi = Y.min(0), Y.max(0)
        c = (lo + hi) / 2
        h = max((hi - lo).max() / 2, 1e-12) * 1.08
        for i in order:
            a.scatter(
                Y[i, 0],
                Y[i, 1],
                s=3.2,
                marker=mk[g[i]],
                facecolor=col[g[i]],
                edgecolor="none",
                alpha=0.8,
                rasterized=True,
            )
        a.set_xlim(c[0] - h, c[0] + h)
        a.set_ylim(c[1] - h, c[1] + h)
        a.set_aspect("equal")
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(True)
            s.set_linewidth(1.2 if n == "PLACE" else 0.6)
            s.set_color("black" if n == "PLACE" else "#8A8A8A")
        a.set_title(NAME.get(n, n), fontsize=7, pad=2.5, loc="center", linespacing=0.95)
        a.set_xlabel("AUC %.2f" % v, fontsize=7, labelpad=2, color="black")
    e = ax.ravel()[ORDER.index(None)]
    e.axis("off")
    e.legend(
        handles=[
            plt.Line2D(
                [], [], ls="", marker=mk[k], color=col[k], markersize=4, markeredgewidth=0, label="Group %d" % (k + 1)
            )
            for k in (0, 1)
        ],
        loc="center",
        fontsize=7,
        handletextpad=0.1,
        borderpad=0,
    )
    fig.subplots_adjust(left=0.005, right=0.995, top=0.9, bottom=0.07, wspace=0.08, hspace=0.42)
    fig.savefig(out, dpi=400)
    check_figure(fig, out, final_width_in=6.5, min_pt=6.9)
    plt.close(fig)
    print({k: round(float(v), 2) for k, v in R.items()})
