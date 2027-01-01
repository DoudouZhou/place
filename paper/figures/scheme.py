"""Overview of the method.  Everything in the panels is computed: the positions and the target by the definition in Section 2.1, the outputs by the trained network.   scheme(NET.npz, OUT.png, WORK FOLDER)"""

import os, sys

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numba  # before the work folder is searched

try:
    from style import *
except (KeyError, OSError):
    print("figure helpers not loaded")
    apply_figure_style = check_figure = lambda *a, **k: {}
import matplotlib

matplotlib.use("Agg")
import numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

BLUE, RED = "#1F4E9E", "#C8102E"
COL = np.array([BLUE, RED, "#E0A100"])


def data(seed, n, p, C, sd=0.2, noise=0.6):
    """three groups with the centers C, every variable is a linear function of two factors plus noise.  Returns the positions of Section 2.1, the data, and the groups"""
    r = np.random.default_rng(seed)
    g = np.sort(r.integers(0, 3, n))
    U = np.array(C)[g] + sd * r.normal(size=(n, 2))
    L = U @ r.normal(size=(2, p))
    L = 0.8 * (L - L.mean(0)) / L.std(0)
    X = L + noise * r.normal(size=(n, p))
    v = L.var(0) + noise**2
    G = (L / v) @ L.T
    G *= n / np.trace(G)
    w, V = np.linalg.eigh(G)
    Z = V[:, [-1, -2]] * np.sqrt(
        w[[-1, -2]]
    )  # the distribution of the noise is the same for all observations, so (2) contains only the means
    assert w[-1] + w[-2] > n * (1 - 1e-9)
    return Z, X, g, V @ (np.sqrt(np.maximum(w, 0))[:, None] * V.T)


def scheme(net, out, W, sizes=(8, 7, 6.5), seeds=(5, 8)):
    sys.path.insert(0, W + "/place")
    import place

    apply_figure_style(sizes=sizes)
    fig = plt.figure(figsize=(6.5, 2.95))
    bg = fig.add_axes([0, 0, 1, 1])
    bg.set_xlim(0, 1)
    bg.set_ylim(0, 1)
    bg.axis("off")
    for y0, t in ((0.525, "Training on simulated data sets"), (0.015, "Application to a new data set")):
        bg.add_patch(
            FancyBboxPatch(
                (0.008, y0), 0.984, 0.46, boxstyle="round,pad=0,rounding_size=.012", fc="#F4F5F7", ec="#C9CDD3", lw=0.7
            )
        )
        bg.text(0.02, y0 + 0.418, t, fontsize=sizes[0], weight="bold", va="center", ha="left")

    def ax(x, y, w, h):
        a = fig.add_axes([x, y, w, h])
        a.set_xticks([])
        a.set_yticks([])
        for s in a.spines.values():
            s.set_linewidth(0.6)
            s.set_visible(True)
            s.set_color("#8A8F98")
        return a

    def lab(x, y, s, size=sizes[1], **k):
        bg.text(x, y, s, fontsize=size, ha="center", va="center", **k)

    def arrow(x0, x1, y, s=None):
        bg.add_patch(
            FancyArrowPatch(
                (x0, y), (x1, y), arrowstyle="-|>", mutation_scale=8, lw=1.1, color="#3A3A3A", shrinkA=0, shrinkB=0
            )
        )
        s and lab((x0 + x1) / 2, y + 0.035, s, sizes[2])

    def network(x, y, note, w=0.105, h=0.225):
        for k in (2, 1, 0):
            bg.add_patch(
                FancyBboxPatch(
                    (x + k * 0.006, y + k * 0.012),
                    w,
                    h,
                    boxstyle="round,pad=0,rounding_size=.008",
                    fc="#DDE6F3",
                    ec=BLUE,
                    lw=0.8,
                    zorder=3 - k,
                )
            )
        for i, s in enumerate(("values", "variables", "pairs")):
            bg.add_patch(
                Rectangle(
                    (x + 0.012, y + h - 0.069 - 0.066 * i), w - 0.024, 0.053, fc="white", ec="#7F97BD", lw=0.5, zorder=4
                )
            )
            bg.text(x + w / 2, y + h - 0.0425 - 0.066 * i, s, fontsize=sizes[2], ha="center", va="center", zorder=5)
        lab(x + w / 2 + 0.006, y - 0.052, note)

    def points(a, Y, c, s=5, **k):
        m = a.scatter(Y[:, 0], Y[:, 1], s=s, c=c, lw=0, **k)
        q = [0.5 * np.ptp(Y[:, i]) for i in (0, 1)]
        e = 1.16 * max(q[0], q[1] * 1.0)
        o = [Y[:, i].min() + q[i] for i in (0, 1)]
        a.set_xlim(o[0] - e, o[0] + e)
        a.set_ylim(o[1] - e, o[1] + e)
        return m

    heat = lambda a, M, c="RdBu_r", v=2.5: a.imshow(
        M, aspect="auto", cmap=c, vmin=-v, vmax=v, interpolation="nearest", rasterized=True
    )
    h, w = 0.27, 0.125
    # training: positions, data, network, estimate, target
    Z, X, g, T = data(seeds[0], 60, 40, [(-1.0, -0.6), (0.1, 1.1), (1.0, -0.5)])
    f = place.fit(X, net)
    Y = f.position(60)
    l = np.sqrt((Y**2).sum(0))
    k = l > 1e-9
    S = (Y[:, k] / l[k]) @ Y[:, k].T
    y = 0.605
    c = y + h / 2
    v = np.abs(T).max() * 0.55
    a = ax(0.035, y, w, h)
    points(a, Z, COL[g])
    lab(0.0975, y - 0.04, "latent positions $\\mathbf{Z}$")
    arrow(0.168, 0.232, c, "draw")
    a = ax(0.24, y, w, h)
    heat(a, (X - X.mean(0)) / X.std(0))
    lab(0.3025, y - 0.04, "data set $\\mathbf{X}$")
    arrow(0.373, 0.437, c)
    network(0.445, y + 0.012, "network")
    arrow(0.572, 0.632, c)
    a = ax(0.64, y, w, h)
    heat(a, S, "PuOr_r", v)
    lab(0.7025, y - 0.04, "estimate $\\mathbf{S}_\\theta(\\mathbf{X})$")
    a = ax(0.85, y, w, h)
    heat(a, T, "PuOr_r", v)
    lab(0.9125, y - 0.04, "target $\\mathbf{T}=(\\mathbf{Z}\\mathbf{Z}^\\top)^{1/2}$")
    bg.add_patch(
        FancyArrowPatch(
            (0.771, c), (0.844, c), arrowstyle="<|-|>", mutation_scale=8, lw=1.1, color=RED, shrinkA=0, shrinkB=0
        )
    )
    lab(0.8075, c + 0.035, "loss", sizes[2], color=RED)
    info = dict(train_error=float(((S - T) ** 2).sum() / 60))
    # application: data, network, coordinates, visualization, curve, errors
    Z, X, g, T = data(seeds[1], 120, 60, [(-1.1, 0.5), (0.2, -0.9), (1.0, 0.7)], sd=0.3, noise=1.6)
    f = place.fit(X, net)
    y = 0.095
    c = y + h / 2
    a = ax(0.035, y, w, h)
    heat(a, (X - X.mean(0)) / X.std(0))
    lab(0.0975, y - 0.04, "data set $\\mathbf{X}$")
    arrow(0.168, 0.232, c)
    network(0.24, y + 0.012, "trained network")
    arrow(0.367, 0.427, c)
    Y = f.position(2)
    a = ax(0.435, y, w, h)
    points(a, Y, COL[g], 4)
    lab(0.4975, y - 0.04, "coordinates")
    a = ax(0.572, y, w, h)
    points(a, f.map(), COL[g], 4)
    lab(0.6345, y - 0.04, "visualization")
    a = ax(0.735, y + 0.045, 0.092, h - 0.045)
    d = np.arange(1, 8)
    a.plot(d, f.curve[:7], color=BLUE, lw=1.2, marker="o", ms=2.4, zorder=3)
    a.axvline(f.d, color=RED, lw=0.8, ls="--")
    a.text(f.d + 0.25, 0.1, "suggested", color=RED, fontsize=sizes[2], ha="left", va="center")
    a.set_ylim(0, 1.05)
    a.set_xlim(0.5, 7.8)
    a.set_xticks([1, 2, 4, 6])
    a.set_xticklabels(["1", "2", "4", "6"], fontsize=sizes[2])
    a.set_yticks([0, 1])
    a.set_yticklabels(["0", "1"], fontsize=sizes[2])
    a.tick_params(length=2, pad=1.5)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    lab(0.781, y - 0.04, "curve $R^2(d)$")
    a = ax(0.848, y, w, h)
    m = points(a, Y, f.error, 4, cmap="viridis_r")
    lab(0.9105, y - 0.04, "expected errors")
    info.update(
        curve=[round(float(z), 3) for z in f.curve[:6]],
        d=int(f.d),
        recovered=float(f.recovered),
        errors=[float(f.error.min()), float(f.error.max())],
    )
    fig.savefig(out, dpi=300, bbox_inches=None)
    return fig, info
