"""Further simulation studies, in the same form as mechanisms.py.

    python -I further_settings.py rivals OUT WORKERS TASKS          python -I further_settings.py place OUT WORKERS TASKS

P  eight groups: distances between the groups, spreads of the groups, a relative change of the data of 1e-9        N  independent noise: silhouette width, recovered proportion
S  positions along a path, along two branches, in a square        G  a group in the center of six others        K  copies with independent errors
"""

import os, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.path.dirname(os.path.abspath(__file__))
import numpy as np, importlib.util as iu
from scipy.stats import spearmanr, rankdata
from scipy.spatial.distance import cdist, pdist

s_ = iu.spec_from_file_location("mechanisms", W + "/mechanisms.py")
X_ = iu.module_from_spec(s_)
sys.modules["mechanisms"] = X_
s_.loader.exec_module(X_)
z01, lin, smooth, gram, true, pcs, parallel, mds = (
    X_.z01,
    X_.lin,
    X_.smooth,
    X_.gram,
    X_.true,
    X_.pcs,
    X_.parallel,
    X_.mds,
)
MODE = sys.argv[1] if len(sys.argv) > 1 else ""


def noisy(r, F, s):
    L = np.sqrt(1 - s) * F
    return z01(L + np.sqrt(s) * r.normal(size=F.shape)), gram(L, np.sqrt(s) * np.ones(F.shape))


def keys(t):
    return {
        "P": [("P", b) for b in range(40)],
        "N": [("N", b) for b in range(40)],
        "S": [("S", c, r, b) for c in range(3) for r in range(2) for b in range(20)],
        "G": [("G", r, b) for r in range(2) for b in range(20)],
        "K": [("K", b) for b in range(40)],
    }[t]


def make(k):
    """list of data sets, and what is needed to judge the output"""
    X_.lib()
    t = k[0]
    n, p = 200, 100
    if t in "PN":
        r = np.random.default_rng([71, k[1]])
        X = z01(r.normal(size=(n, p)))
        ref = r.normal(size=(n, 2))
        if t == "N":
            return [X], dict(ref=ref)
        G, q = 8, 4
        C = r.normal(size=(G, q)) * np.exp(0.6 * r.normal(size=(G, 1)))
        sd = np.exp(r.uniform(np.log(0.1), np.log(0.8), G))
        g = np.repeat(np.arange(G), n // G)
        Z = C[g] + sd[g, None] * r.normal(size=(n, q))
        s = r.uniform(0.3, 0.6)
        F = z01(Z @ r.normal(size=(q, p)))
        X, Q = noisy(r, F, s)
        return [X, X * (1 + 1e-9 * np.random.default_rng([72, k[1]]).normal(size=X.shape))], dict(g=g, Zt=true(Q)["Zt"])
    if t == "S":
        c, h, b = k[1:]
        r = np.random.default_rng([20261229, 1, c, h, b])
        u = r.uniform(0, 1, n)
        if c == 0:
            Z = np.c_[u, 0.08 * r.normal(size=n)]
        elif c == 1:
            up = r.random(n) < 0.5
            Z = np.c_[u, np.where(up, 1, -1) * 0.6 * np.maximum(u - 0.5, 0) + 0.05 * r.normal(size=n)]
        else:
            Z = np.c_[u, r.uniform(0, 1, n)]
        s = r.uniform(0.3, 0.6)
        F = z01(Z @ r.normal(size=(2, p))) if h == 0 else smooth(r, Z, p, r.uniform(0.3, 0.6))
        X, Q = noisy(r, F, s)
        return [X], dict(t=u if c < 2 else None, Zt=true(Q)["Zt"])
    if t == "G":
        h, b = k[1:]
        K = 6
        V = np.eye(K) - 1 / K
        V = V / np.linalg.norm(V, axis=1, keepdims=True)
        U = np.linalg.svd(V.T, full_matrices=False)[0][:, : K - 1]
        C = np.r_[np.zeros((1, K - 1)), V @ U]
        r = np.random.default_rng([20261229, 2, h, b])
        g = np.repeat(np.arange(K + 1), 30)
        n = len(g)
        Z = C[g] + 0.15 * r.normal(size=(n, K - 1))
        s = r.uniform(0.3, 0.6)
        F = lin(r, Z, p) if h == 0 else smooth(r, Z, p, r.uniform(0.5, 1.0))
        X, Q = noisy(r, F, s)
        return [X], dict(g=g, Zt=true(Q)["Zt"])
    if t == "K":  # as setting (e) of exam C, but the copies have independent errors with standard deviation 0.1
        X, g = X_.calculated(k[1], "d")
        r = np.random.default_rng([73, k[1]])
        Y = z01(X[:, r.choice(p, 5, replace=False)])
        X = np.c_[X, Y[:, r.choice(5, 100)] + 0.1 * r.normal(size=(n, 100))]
        return [X[:, r.permutation(200)]], dict(g=g)


def clumpy(Y):
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    return max(silhouette_score(Y, KMeans(k, n_init=5, random_state=0).fit_predict(Y)) for k in (2, 3, 4, 5, 6, 8))


def same(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    return float(np.linalg.svd(a.T @ b, compute_uv=False).sum() ** 2 / ((a**2).sum() * (b**2).sum()))


def judge(t, Y, c):
    """Y: outputs for the data sets of make(k)"""
    from sklearn.model_selection import cross_val_predict, KFold
    from sklearn.neighbors import KNeighborsRegressor

    y = Y[0]
    if t == "N":
        return dict(silhouette=clumpy(y[:, :2]))
    if t == "P":
        g, Z = c["g"], c["Zt"]
        m = lambda M: np.stack([M[g == k].mean(0) for k in range(8)])
        d = lambda M: pdist(m(M))
        s = lambda M: np.array([np.sqrt(((M[g == k] - M[g == k].mean(0)) ** 2).sum(1).mean()) for k in range(8)])
        return dict(between=spearmanr(d(y), d(Z))[0], spread=spearmanr(s(y), s(Z))[0], again=same(y, Y[1]))
    if t == "S":
        o = dict(distances=spearmanr(pdist(y), pdist(c["Zt"]))[0])
        if c["t"] is not None:
            q = cross_val_predict(KNeighborsRegressor(10), y, c["t"], cv=KFold(5, shuffle=True, random_state=0))
            o["location"] = 1 - ((c["t"] - q) ** 2).sum() / ((c["t"] - c["t"].mean()) ** 2).sum()
        return o
    if t == "G":
        g = c["g"]
        m = np.stack([y[g == a].mean(0) for a in range(7)])
        e = cdist(m, m)
        return dict(
            order=float(e[0, 1:].max() < e[1:, 1:][np.triu_indices(6, 1)].min()),
            distances=spearmanr(pdist(y), pdist(c["Zt"]))[0],
        )
    if t == "K":
        g = c["g"]
        a = X_.near(cdist(y, y), 10)
        return dict(same=float((g[a] == g[:, None]).mean()))


def rivals(k):
    import umap
    from sklearn.manifold import TSNE

    L, c = make(k)
    t = k[0]
    R = []
    o = []
    for X in L:
        X = X[:, X.std(0) > 1e-12]
        x = z01(X)
        C, s = pcs(x)
        a = parallel(X, s, np.random.default_rng(1))
        C1 = cdist(x, x, "cityblock")
        ts = lambda M: TSNE(2, init="pca", random_state=0).fit_transform(M).astype(float)
        E = {
            "PCA, two axes": C[:, :2],
            "PCA": C[:, :a],
            "MDS, Manhattan": mds(C1)[:, :2],
            "t-SNE": ts(C[:, :50]),
            "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(C[:, :50]).astype(float),
        }
        if t == "G":
            E["PCA, five axes"] = C[:, :5]
        if t == "P":
            E["PCA, ten axes"] = C[:, :10]
        if t == "K":
            S = np.abs(np.corrcoef(x.T))
            for q in (0.9, 0.7, 0.5):
                keep = []
                for j in range(x.shape[1]):
                    if not keep or S[j, keep].max() < q:
                        keep.append(j)
                E["t-SNE, threshold %.1f" % q] = ts(pcs(x[:, keep])[0][:, :50])
        o.append(E)
    if t == "N":
        R.append(dict(task=t, key=str(k[1:-1]), rep=k[-1], method="normal sample", **judge(t, [c["ref"]], c)))
    return R + [dict(task=t, key=str(k[1:-1]), rep=k[-1], method=m, **judge(t, [E[m] for E in o], c)) for m in o[0]]


def draw(k):
    sys.path.append(os.environ["PLACE_DIR"] + "/place")
    import place

    L, c = make(k)
    t = k[0]
    res = [place.fit(X[:, X.std(0) > 1e-12]) for X in L]
    b = dict(task=t, key=str(k[1:-1]), rep=k[-1], net=0, recovered=res[0].recovered)
    q = [r.coordinates(r.n) for r in res]
    q = [y[:, np.abs(q[0]).max(0) > 1e-9] if (np.abs(q[0]).max(0) > 1e-9).any() else y[:, :1] for y in q]
    return [
        dict(b, method=m, **judge(t, Y, c))
        for m, Y in {"PLACE, coordinates": q, "PLACE, visualization": [r.visualization() for r in res]}.items()
    ]


def main():
    import pandas as pd, multiprocessing as mp, time

    out, workers, tasks = sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
    few = int(os.environ.get("REPS", 0))
    with mp.get_context("spawn").Pool(workers) as pool:
        for t in tasks:
            t0 = time.time()
            K = [k for k in keys(t) if not few or k[-1] < few]
            R = []
            if MODE == "rivals":
                for q in pool.imap_unordered(rivals, K):
                    R += q
            else:
                for q in pool.imap_unordered(draw, K):
                    R += q
            pd.DataFrame(R).to_csv(f"{out}_{t}.csv", index=False)
            print(t, "finished, %.0f s" % (time.time() - t0), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
