"""Positions that spell a word, and four ways in which the variables depend on them.   python -I word.py NET.npz OUT.npz N P
Every variable depends on a random linear function of two coordinates with variance one over the observations.  The true positions are computed from the definition: average over the variables of the squared Wasserstein distance, every variable scaled to variance one.
"""

import os, sys, time, warnings

warnings.filterwarnings("ignore")
W = os.environ["PLACE_DIR"]
net, out, n, p = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
import numpy as np, umap
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.path import Path

sys.path.insert(0, W + "/place")
import place

r = np.random.default_rng(2026)
z01 = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-12)


def area(P):
    return abs(sum(0.5 * np.sum(s[:-1, 0] * s[1:, 1] - s[1:, 0] * s[:-1, 1]) for s in P))


def word(text, n, tall):
    t = TextPath((0, 0), text, size=1, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    b = t.get_extents()
    P = t.to_polygons()
    q = []
    while len(q) < n:  # points spread evenly: a new point keeps a minimum distance from the others
        c = np.c_[r.uniform(b.x0, b.x1, 4000), r.uniform(b.y0, b.y1, 4000)]
        ins = np.zeros(4000, int)
        for s in P:
            ins += Path(s).contains_points(c)
        for u in c[ins % 2 == 1]:
            if len(q) == n:
                break
            if (
                not q
                or np.min(((np.array(q) - u) ** 2).sum(1)) > (0.62 * np.sqrt(area(P) / n)) ** 2
                or r.random() < 0.02
            ):
                q.append(u)
    q = np.array(q)
    return (q - q.mean(0)) * [1, tall]


Z = word("PLACE", n, 1.0)
B = r.normal(size=(2, p))


def positions(L, S):  # L: means, S: standard deviations of the variables given the observation
    S = np.broadcast_to(S, L.shape)
    v = L.var(0) + (S**2).mean(0)
    A = np.c_[L / np.sqrt(v), S / np.sqrt(v)] / np.sqrt(L.shape[1])
    A = A - A.mean(0)
    U, s, _ = np.linalg.svd(A, full_matrices=False)
    print("   variance of the position on two axes %.4f" % ((s[:2] ** 2).sum() / (s**2).sum()))
    return U[:, :2] * s[:2]


few = p // int(os.environ.get("FEW", 25))
on = np.zeros(p)
on[r.permutation(p)[:few]] = 1
c = Z - Z.mean(0)
w_, V_ = np.linalg.eigh(np.cov(c.T))
A_ = V_.T @ B  # the coefficients on the two principal directions of the word
for k in (np.where(on > 0)[0], np.where(on == 0)[0]):
    h = len(k) // 2
    A_[:, k[h : 2 * h]] = A_[:, k[:h]] * np.array(
        [[1.0], [-1.0]]
    )  # variables in pairs whose coefficients differ only in the sign of the second one, so the true positions keep the upright shape of the word
B = V_ @ A_
L = z01(Z @ B)
b = os.environ.get("SDLIN")
sd = 1 + float(b) * L / np.abs(L).max() if b else np.exp(float(os.environ.get("LOGSD", 0.6)) * L)
X = {
    "means": L + 0.7 * r.normal(size=(n, p)),
    "standard deviations": sd * r.normal(size=(n, p)),
    "few informative variables": on * L
    + np.where(on > 0, float(os.environ.get("NOISE", 0.2)), 1.0) * r.normal(size=(n, p)),
}
T = {
    "means": positions(L, 0.7),
    "standard deviations": positions(0 * L, sd),
    "few informative variables": positions(on * L, np.where(on > 0, float(os.environ.get("NOISE", 0.2)), 1.0)),
}
Y = X["means"]
C = z01(Y[:, r.choice(p, 5, replace=False)])
R = np.stack(
    [
        (C[:, i] + 6) / (C[:, j] + 6) ** e
        for i, j, e in ((*r.choice(5, 2, replace=False), r.choice([1, 2])) for _ in range(p))
    ],
    1,
)
X["computed variables"] = np.c_[Y, R]
T["computed variables"] = T["means"]
m = r.random((n, p)) < 0.02
X["outliers"] = np.where(m, Y * r.uniform(10, 30, (n, p)), Y)
T["outliers"] = T[
    "means"
]  # two percent of the values of the first setting are multiplied by a number between 10 and 30
X["heavy-tailed noise"] = L + float(os.environ.get("TAIL", 0.4)) * r.standard_t(1.5, (n, p))
T["heavy-tailed noise"] = positions(
    L, 0.0
)  # noise with a t distribution with 1.5 degrees of freedom; the positions are computed from the means


def mds(D):
    J = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-J @ (D**2) @ J / 2)
    return V[:, ::-1][:, :2] * np.sqrt(np.maximum(w[::-1][:2], 0))


def rho(Y, Z):
    Y = Y - Y.mean(0)
    Q = Z - Z.mean(0)
    return np.linalg.svd(Y.T @ Q, compute_uv=False).sum() ** 2 / ((Y**2).sum() * (Q**2).sum())


O = dict(Z=Z)
for name, x in X.items():
    if os.environ.get("ONLY") and name not in os.environ["ONLY"].split(","):
        continue
    x = z01(x)
    U, s, _ = np.linalg.svd(x, full_matrices=False)
    C = U[:, :50] * s[:50]
    a = time.time()
    f = place.fit(x, net)
    b = time.time()
    D1 = cdist(x, x, "cityblock")
    O[name + "|true"] = T[name]
    M = (
        {"PLACE": f.position(2), "PLACE, visualization": f.map(), "PCA": C[:, :2], "MDS, Manhattan": mds(D1)}
        if os.environ.get("FAST")
        else {
            "PLACE": f.position(2),
            "PLACE, visualization": f.map(),
            "PCA": C[:, :2],
            "MDS, Manhattan": mds(D1),
            "t-SNE": TSNE(init="pca", random_state=0).fit_transform(C),
            "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(C),
        }
    )
    for m, y in M.items():
        O[name + "|" + m] = np.asarray(y, float)
    print(
        name,
        "%.0f s" % (b - a),
        "recovered %.2f" % f.recovered,
        " ".join("%s %.3f" % (m, rho(np.asarray(y, float), T[name])) for m, y in M.items()),
        flush=True,
    )
    np.savez_compressed(out, **O)
