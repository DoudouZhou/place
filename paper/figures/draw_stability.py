"""Figure 3, the stability of the results when computed variables are added to real data.
stability(csv, npz, name): left, the two-dimensional outputs of four methods for one data set before and after the addition; right, the proportion of the ten nearest neighbors that are kept, one point for each data set.
"""


def stability(csv, npz, width=6.5, height=2.45, shown=("t-SNE", "UMAP", "Meta", "PLACE, visualization"), drop=()):
    import numpy as np, pandas as pd, matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    t = pd.read_csv(csv)
    t = t[~t.name.isin(drop)].pivot_table(index="name", columns="method", values="kept")
    Z = np.load(npz, allow_pickle=False)
    INFO = {"n": len(t), "mean": t.mean().round(3).to_dict(), "median": t.median().round(3).to_dict()}
    fig = plt.figure(figsize=(width, height))
    L = GridSpec(2, len(shown), fig, left=0.036, right=0.555, top=0.905, bottom=0.03, wspace=0.07, hspace=0.07)
    R = GridSpec(1, 1, fig, left=0.735, right=0.985, top=0.905, bottom=0.155)

    def fit(A, B):  # B is rotated onto A, and both are scaled to the same size
        A, B = A - A.mean(0), B - B.mean(0)
        U, s, V = np.linalg.svd(B.T @ A)
        B = B @ U @ V
        return A / np.sqrt((A**2).sum()), B / np.sqrt((B**2).sum())

    for c, m in enumerate(shown):
        A, B = fit(Z[m + "|before"].astype(float), Z[m + "|after"].astype(float))
        u = np.linalg.svd(A, full_matrices=False)[0][:, 0]
        col = np.argsort(np.argsort(u))
        o = np.random.default_rng(0).permutation(len(col))
        for k, Y in enumerate((A, B)):
            a = fig.add_subplot(L[k, c])
            a.scatter(Y[o, 0], Y[o, 1], c=col[o], cmap="viridis", s=3.2, lw=0, rasterized=True)
            a.set_xticks([])
            a.set_yticks([])
            r = np.abs(Y - (Y.max(0) + Y.min(0)) / 2).max() * 1.08
            q = (Y.max(0) + Y.min(0)) / 2
            a.set_xlim(q[0] - r, q[0] + r)
            a.set_ylim(q[1] - r, q[1] + r)
            for s in a.spines.values():
                s.set_visible(True)
                s.set_linewidth(0.5)
                s.set_color("#9A9A9A")
            if k == 0:
                a.set_title("PLACE (visual)" if m.startswith("PLACE") else m, loc="center", fontsize=8, pad=3)
            if c == 0:
                a.set_ylabel(("Original data", "Variables added")[k], fontsize=7.5, labelpad=3)
    a = fig.add_subplot(R[0])
    rows = [
        ("PCA", "PCA"),
        ("PLACE, coordinates", "PLACE"),
        None,
        ("MDS", "MDS"),
        ("t-SNE", "t-SNE"),
        ("UMAP", "UMAP"),
        ("KSE", "KSE"),
        ("Meta", "Meta"),
        ("PLACE, visualization", "PLACE (visual)"),
    ]
    y = 0
    ticks = []
    g = np.random.default_rng(3)
    for r in rows:
        if r is None:
            y += 0.55
            continue
        v = np.sort(t[r[0]].to_numpy())
        p = r[0].startswith("PLACE")
        col = "#C8102E" if p else "#1F4E9E"
        off = np.zeros(len(v))
        for i in range(len(v)):  # points that would overlap are moved apart vertically
            for h in (0, 0.14, -0.14, 0.28, -0.28, 0.42, -0.42):
                if all(abs(v[i] - v[j]) > 0.021 or abs(h - off[j]) > 0.12 for j in range(i)):
                    off[i] = h
                    break
        a.scatter(v, y + off, s=7, c=col, lw=0, alpha=0.75, zorder=3, clip_on=False)
        a.plot([np.median(v)] * 2, [y - 0.4, y + 0.4], color="black", lw=1.4, zorder=4)
        ticks.append((y, r[1]))
        y += 1.1
    a.set_yticks([q for q, _ in ticks])
    a.set_yticklabels([n for _, n in ticks], fontsize=7.5)
    a.set_ylim(y - 0.45, -0.65)
    a.set_xlim(0, 1)
    a.set_xticks([0, 0.25, 0.5, 0.75, 1])
    a.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    a.set_xlabel("Proportion of neighbors kept", fontsize=8)
    a.tick_params(axis="y", length=0)
    a.grid(axis="x", color="#E3E6EA", lw=0.6, zorder=0)
    a.set_axisbelow(True)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
    return fig, INFO, t
