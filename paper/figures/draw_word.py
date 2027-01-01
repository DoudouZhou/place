"""Figure S6, positions that form a word.   word(src, out)   src: file of word.py"""

import os
from style import *
import numpy as np, matplotlib.pyplot as plt

ROWS = [
    ("means", "Means"),
    ("outliers", "Outliers"),
    ("few informative variables", "Few informative\nvariables"),
    ("computed variables", "Computed\nvariables"),
]
COLS = [
    ("true", "True positions"),
    ("PCA", "PCA"),
    ("MDS, Manhattan", "MDS"),
    ("t-SNE", "t-SNE"),
    ("UMAP", "UMAP"),
    ("PLACE", "PLACE"),
]


def word(src, out):
    apply_figure_style(frame="none", sizes=(9, 8, 7))
    q = np.load(src)
    W0 = q["Z"] - q["Z"].mean(0)
    R = [r for r in ROWS if r[0] + "|PLACE" in q.files]
    col = (W0[:, 0] - W0[:, 0].min()) / np.ptp(W0[:, 0])
    S = {}
    fig, ax = plt.subplots(len(R), len(COLS), figsize=(6.5, 0.5 * len(R) + 0.22), squeeze=False)
    for i, (r, rn) in enumerate(R):
        Z = q[r + "|true"] - q[r + "|true"].mean(0)
        U, _, V = np.linalg.svd(Z.T @ W0)
        Z = Z @ U @ V
        h = np.abs(Z).max(0) * [1.12, 1.3]
        h = h if i else h
        h[1] = max(h[1], h[0] * 0.5)
        h[0] = h[1] / 0.5  # the true positions of this setting, turned such that the word can be read
        for j, (c, cn) in enumerate(COLS):
            a = ax[i, j]
            if c == "true":
                Y = Z
            else:  # rotation, reflection, and scale that agree best with the true positions
                Y = np.asarray(q[f"{r}|{c}"], float)
                Y = Y - Y.mean(0)
                U, s, V = np.linalg.svd(Y.T @ Z)
                S[r, c] = s.sum() ** 2 / ((Y**2).sum() * (Z**2).sum())
                Y = Y @ U @ V
                Y = Y * np.sqrt((Z**2).sum() / (Y**2).sum())
                f_ = (np.abs(Y) / (h * 0.97)).max()
                Y = Y / max(f_, 1.0)
                (
                    print(r, c, "reduced by %.2f" % f_) if f_ > 1 else None
                )  # an output that does not fit in the panel is reduced in size
            a.scatter(Y[:, 0], Y[:, 1], s=1.5, c=col, cmap="turbo", lw=0, rasterized=True)
            a.set_xlim(-h[0], h[0])
            a.set_ylim(-h[1], h[1])
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            for z in a.spines.values():
                z.set_visible(True)
                z.set_linewidth(0.5)
                z.set_color("#B5B5B5")
            if i == 0:
                a.set_title(cn, fontsize=8, pad=3, loc="center")
            if j == 0:
                a.text(-0.06, 0.5, rn, transform=a.transAxes, ha="right", va="center", fontsize=8, linespacing=1.05)
    fig.subplots_adjust(
        left=0.142, right=0.998, top=1 - 0.2 / (0.5 * len(R) + 0.22), bottom=0.01, wspace=0.05, hspace=0.07
    )
    fig.savefig(out, dpi=400)
    check_figure(fig, out, final_width_in=6.5, min_pt=7)
    plt.close(fig)
    print({k: round(float(v), 3) for k, v in S.items()})
