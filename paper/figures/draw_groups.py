"""Figure 4, and a figure with the other three data sets"""


def public(files, out=None, width=6.5):
    """Three public data sets (rows) and nine methods (columns) for the supplement.  files: outputs of groups_methods.py and groups_more_methods.py"""
    import numpy as np, matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist
    from matplotlib import colormaps as cm

    Z = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        Z.update({k: z[k] for k in z.files})
    L = [
        ("fashion", "Clothes"),
        ("ORL", "Faces"),
        ("texts", "Books"),
    ]  # the other four data sets are shown in the main text
    M = [
        ("PCA", "PCA"),
        ("MDS", "MDS\nMan."),
        ("t-SNE", "t-SNE\nEuc."),
        ("t-SNE1", "t-SNE\nMan."),
        ("UMAP", "UMAP\nEuc."),
        ("UMAP1", "UMAP\nMan."),
        ("KSE", "KSE"),
        ("Meta", "Meta"),
        ("PLACE", "PLACE\n(visual)"),
    ]

    def same(Y, y, k=10):
        d = cdist(Y, Y)
        np.fill_diagonal(d, np.inf)
        return (y[np.argsort(d, 1)[:, :k]] == y[:, None]).mean()

    def colors(n, y):
        k = y.max() + 1
        if n == "time course":
            return cm["viridis"](np.linspace(0, 0.95, k))[y]
        if k <= 3:
            return np.array([[0.13, 0.4, 0.67, 1], [0.93, 0.62, 0.0, 1], [0.78, 0.11, 0.2, 1]])[y]
        if k <= 10:
            return cm["tab10"](np.arange(k))[y]
        c = cm["hsv"](np.linspace(0, 1, k, endpoint=False))
        c[:, :3] *= np.where(np.arange(k) % 2, 0.62, 0.9)[:, None]
        return c[np.random.default_rng(3).permutation(k)][y]

    fig, ax = plt.subplots(len(L), len(M), figsize=(width, width * 0.415))
    R = {}
    for i, (n, t) in enumerate(L):
        y = Z[n + "|y"].astype(int)
        c = colors(n, y)
        o = np.random.default_rng(0).permutation(len(y))
        v = {m: same(Z[f"{n}|{m}"].astype(float), y) for m, _ in M}
        best = max(round(x, 2) for x in v.values())
        for j, (m, s) in enumerate(M):
            a, Y = ax[i, j], Z[f"{n}|{m}"].astype(float)
            lo, hi = Y.min(0), Y.max(0)
            q = (lo + hi) / 2
            h = (hi - lo).max() / 2 * 1.06
            R[n, m] = v[m]
            a.scatter(Y[o, 0], Y[o, 1], s=0.9 if len(y) > 700 else 2.0, c=c[o], lw=0, rasterized=True)
            a.set_xlim(q[0] - h, q[0] + h)
            a.set_ylim(q[1] - h, q[1] + h)
            a.set_aspect("equal")
            a.set_xticks([])
            a.set_yticks([])
            for z in a.spines.values():
                z.set_visible(True)
                z.set_linewidth(0.5)
                z.set_color("#9A9A9A")
            a.set_xlabel("%.2f" % v[m], fontsize=7, labelpad=1.2, weight="bold" if round(v[m], 2) == best else "normal")
            if i == 0:
                a.set_title(s, fontsize=7.5, pad=3, loc="center", linespacing=1.05)
            if j == 0:
                a.set_ylabel(t, fontsize=7.5, labelpad=2.5)
    fig.subplots_adjust(left=0.032, right=0.998, top=0.885, bottom=0.06, wspace=0.07, hspace=0.23)
    return fig, R


def groups(files, width=6.5, height=4.45):
    """Four public data sets (rows) and five methods (columns) for the main text.  files: outputs of groups_methods.py and groups_more_methods.py"""
    import numpy as np, matplotlib.pyplot as plt
    from scipy.spatial.distance import cdist
    from matplotlib import colormaps as cm

    Z = {}
    for f in files:
        z = np.load(f, allow_pickle=False)
        Z.update({k: z[k] for k in z.files})
    L = [("digits", "Digits"), ("COIL20", "Objects"), ("cell cycle", "Cell cycle"), ("time course", "Stem cells")]
    M = [("PCA", "PCA"), ("t-SNE", "t-SNE"), ("UMAP", "UMAP"), ("Meta", "Meta"), ("PLACE", "PLACE (visual)")]

    def same(Y, y, k=10):
        d = cdist(Y, Y)
        np.fill_diagonal(d, np.inf)
        return (y[np.argsort(d, 1)[:, :k]] == y[:, None]).mean()

    def colors(n, y):
        k = y.max() + 1
        if n == "time course":
            return cm["viridis"](np.linspace(0, 0.95, k))[y]
        if k <= 3:
            return np.array([[0.13, 0.4, 0.67, 1], [0.93, 0.62, 0.0, 1], [0.78, 0.11, 0.2, 1]])[y]
        if k <= 10:
            return cm["tab10"](np.arange(k))[y]
        c = cm["hsv"](np.linspace(0, 1, k, endpoint=False))
        c[:, :3] *= np.where(np.arange(k) % 2, 0.62, 0.9)[:, None]
        return c[np.random.default_rng(3).permutation(k)][y]

    fig, ax = plt.subplots(len(L), len(M), figsize=(width, height))
    fig.subplots_adjust(left=0.036, right=0.998, top=0.952, bottom=0.036, wspace=0.05, hspace=0.16)
    R = {}
    for i, (n, t) in enumerate(L):
        y = Z[n + "|y"].astype(int)
        c = colors(n, y)
        o = np.random.default_rng(0).permutation(len(y))
        v = {m: same(Z[f"{n}|{m}"].astype(float), y) for m, _ in M}
        best = max(round(x, 2) for x in v.values())
        for j, (m, s) in enumerate(M):
            a = ax[i, j]
            Y = Z[f"{n}|{m}"].astype(float)
            Y = Y - Y.mean(0)
            U, _, V = np.linalg.svd(Y, full_matrices=False)
            Y = Y @ V.T  # turned such that the longer side is horizontal
            b = a.get_window_extent()
            r = b.height / b.width
            lo, hi = Y.min(0), Y.max(0)
            q = (lo + hi) / 2
            h = max((hi - lo)[0] / 2, (hi - lo)[1] / 2 / r) * 1.05
            R[n, m] = v[m]
            a.scatter(Y[o, 0], Y[o, 1], s=1.7 if len(y) > 700 else 4.2, c=c[o], lw=0, rasterized=True)
            a.set_xlim(q[0] - h, q[0] + h)
            a.set_ylim(q[1] - h * r, q[1] + h * r)
            a.set_xticks([])
            a.set_yticks([])
            for z in a.spines.values():
                z.set_visible(True)
                z.set_linewidth(0.5)
                z.set_color("#9A9A9A")
            a.text(
                0.985,
                0.03,
                "%.2f" % v[m],
                transform=a.transAxes,
                ha="right",
                va="bottom",
                fontsize=7.5,
                weight="bold" if round(v[m], 2) == best else "normal",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.0),
            )
            if i == 0:
                a.set_title(s, fontsize=8, pad=3, loc="center")
            if j == 0:
                a.set_ylabel(t, fontsize=8, labelpad=3)
    return fig, R
