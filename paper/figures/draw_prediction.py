"""Prediction of single outcomes, not shown in the paper"""


def prediction(csv, width=6.5, height=2.05):
    """Prediction of 27 outcomes: PLACE against four other methods, one point for each outcome.  csv: accuracy of every method for every outcome, averaged over 2, 5, and 10 coordinates and two prediction methods"""
    import numpy as np, pandas as pd, matplotlib.pyplot as plt

    t = pd.read_csv(csv, index_col=0)
    cl = np.array([u.endswith("|class") for u in t.index])
    y = t["PLACE|"].to_numpy()
    M = [
        ("PCA", "PCA|standardized"),
        ("MDS", "MDS, Manhattan|standardized"),
        ("t-SNE", "t-SNE|standardized"),
        ("UMAP", "UMAP|standardized"),
        ("KSE", "Kernel-spectral embedding|standardized"),
    ]
    fig, ax = plt.subplots(1, len(M), figsize=(width, height), sharey=True)
    lo, hi = -0.06, 0.86
    R = {}
    for a, (n, c) in zip(ax, M):
        x = t[c].to_numpy()
        a.fill_between([lo, hi], [lo, hi], [hi, hi], color="#E8EEF7", lw=0, zorder=0)
        a.plot([lo, hi], [lo, hi], color="#8A8F98", lw=0.8, zorder=1)
        for k, m, col, s in ((~cl, "o", "#1F4E9E", 15), (cl, "^", "#C8102E", 17)):
            a.scatter(x[k], y[k], s=s, marker=m, c=col, lw=0.4, edgecolor="white", zorder=3, clip_on=False)
        a.set_xlim(lo, hi)
        a.set_ylim(lo, hi)
        a.set_aspect("equal")
        a.set_xticks([0, 0.4, 0.8])
        a.set_yticks([0, 0.4, 0.8])
        a.set_xlabel(n)
        R[n] = (int((y > x).sum()), len(x), float((y - x)[~cl].mean()), float((y - x)[cl].mean()))
        a.text(0.03, 0.97, "%d of %d" % R[n][:2], transform=a.transAxes, ha="left", va="top", fontsize=7)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    H = [
        Line2D([], [], ls="", marker="o", ms=4.2, mfc="#1F4E9E", mec="white", mew=0.4, label="Continuous outcome"),
        Line2D([], [], ls="", marker="^", ms=4.6, mfc="#C8102E", mec="white", mew=0.4, label="Categorical outcome"),
        Patch(fc="#E8EEF7", ec="#8A8F98", lw=0.5, label="PLACE more accurate"),
    ]
    ax[0].set_ylabel("PLACE")
    fig.subplots_adjust(left=0.056, right=0.997, top=0.985, bottom=0.285, wspace=0.12)
    fig.legend(
        handles=H, loc="lower center", ncols=3, fontsize=7.5, handletextpad=0.4, columnspacing=2.2, borderaxespad=0.1
    )
    return fig, R
