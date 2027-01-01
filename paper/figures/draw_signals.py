"""Figures 2 and S5"""

import numpy as np, matplotlib.pyplot as plt
from scipy.stats import norm

KEY = {
    "PCA": "PCA | standardized, parallel analysis | default",
    "MDS1": "MDS, Manhattan | standardized, 2 | default",
    "tSNE": "t-SNE | standardized, 30 | default",
    "tSNE1": "t-SNE, Manhattan | standardized, 30 | default",
    "UMAP": "UMAP | standardized, 15 | default",
    "UMAP1": "UMAP, Manhattan | standardized, 15 | default",
    "KSE": "Kernel-spectral embedding | standardized, 0.5, eigenvectors 2 to 3 | default",
    "Meta": "Meta-visualization | standardized | default",
}
LINES = [
    (KEY["PCA"], "PCA", "#1F4E9E", "s", "-", 1.1),
    (KEY["MDS1"], "MDS, Manhattan", "#2E8B57", "^", "-", 1.1),
    (KEY["tSNE"], "t-SNE", "#7A5195", "D", "-", 1.1),
    (KEY["UMAP"], "UMAP", "#3A3A3A", "v", "-", 1.1),
    ("coordinates", "PLACE", "#C8102E", "o", "-", 2.0),
    ("visualization", "PLACE (visual)", "#C8102E", "o", (0, (4, 1.5)), 1.1),
]


def signals(src, out, sizes=(8, 7.5, 7)):
    o = np.load(src, allow_pickle=False)
    I = [str(s).split("|") for s in o["index"]]
    C = [str(c) for c in o["columns"]]
    M = o["mean"]
    apply_figure_style(sizes=sizes)
    fig, ax = plt.subplots(2, 4, figsize=(6.5, 3.1), sharex="col", sharey=True)
    X = np.array([0.25, 0.5, 1, 2, 4, 8])
    h = []
    for a, k in enumerate(("mean", "variance", "skewness", "dependence")):
        for b, p in enumerate((100, 500)):
            q = ax[b, a]
            r = []
            e = np.sqrt(100 * X / p)
            S = {
                "mean": 0.33 * e,
                "variance": np.exp(2 * e * np.arctanh(0.24)),
                "skewness": 0.41 * e,
                "dependence": 0.17 * np.sqrt(X) * 100 / p,
            }[
                k
            ]  # size of the difference in every variable
            for c, n, col, m, ls, lw in LINES:
                y = [
                    M[[i for i, v in enumerate(I) if v[0] == k and int(v[1]) == p and float(v[2]) == x][0], C.index(c)]
                    for x in X
                ]
                (l,) = q.plot(
                    S,
                    y,
                    color=col,
                    marker=m,
                    ls=ls,
                    lw=lw,
                    ms=3.4 if n != "PLACE (visual)" else 2.6,
                    mfc=col if n != "PLACE (visual)" else "white",
                    label=n,
                    zorder=3 + (n == "PLACE"),
                    clip_on=False,
                )
                r.append(l)
            t = {
                "mean": [0.1, 0.2, 0.4, 0.8],
                "variance": [1.2, 1.5, 2, 3, 4],
                "skewness": [0.1, 0.2, 0.4, 0.8],
                "dependence": [0.02, 0.05, 0.1, 0.2, 0.4],
            }[k]
            q.set_xscale("log")
            q.set_xticks(t)
            q.set_xticklabels(["%g" % x for x in t])
            q.minorticks_off()
            q.set_ylim(0.4, 1.0)
            q.set_yticks([0.4, 0.6, 0.8, 1.0])
            h = r
            if b == 0:
                q.set_title(k.capitalize(), loc="center")
            if a == 0:
                q.set_ylabel(f"AUC, $p={p}$")
            if b == 1:
                q.set_xlabel(
                    {
                        "mean": "Difference (standard dev.)",
                        "variance": "Ratio",
                        "skewness": "Absolute value",
                        "dependence": "Proportion explained",
                    }[k]
                )
    fig.legend(
        handles=h,
        loc="lower center",
        ncol=6,
        fontsize=sizes[2],
        frameon=False,
        columnspacing=1.1,
        handlelength=2.0,
        handletextpad=0.4,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.235, wspace=0.1, hspace=0.14)
    fig.savefig(out, dpi=300)
    return fig


def tails(src, out, sizes=(8, 7.5, 7)):
    o = np.load(src, allow_pickle=False)
    C = [str(c) for c in o["columns"]]
    M = o["mean"]
    apply_figure_style(sizes=sizes)
    fig, q = plt.subplots(figsize=(4.2, 2.6))
    x = np.arange(6)
    for c, n, col, m, ls, lw in LINES:
        q.plot(
            x,
            M[:, C.index(c)],
            color=col,
            marker=m,
            ls=ls,
            lw=lw,
            ms=3.6 if n != "PLACE (visual)" else 2.8,
            mfc=col if n != "PLACE (visual)" else "white",
            label=n,
            zorder=3 + (n == "PLACE"),
        )
    q.set_xticks(x)
    q.set_xticklabels(["1", "1.5", "2", "3", "5", "normal"])
    q.set_xlabel("Degrees of freedom of the noise")
    q.set_ylabel("Recovered neighbors")
    q.set_ylim(0, 0.9)
    q.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=sizes[2], frameon=False)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    return fig
