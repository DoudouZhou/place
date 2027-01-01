"""Clustering, ordering, and tests that use the output of every method instead of the original variables (Table 3).

    python -I subsequent_analyses.py clusters OUT.csv U,R       adjusted Rand index of K-means, seven data sets with known groups (U) and 127 pairs of groups of recordings (R)
    python -I subsequent_analyses.py order OUT.csv              rotated objects (COIL-20) and time course of the stem cells
    python -I subsequent_analyses.py tests OUT.csv              permutation test based on the energy distance, 15 recordings from each group, three times

Every method has its default settings. PLACE has the suggested number of dimensions, PCA the number selected by parallel analysis, and the other methods two dimensions."""

import os, sys, time, types, warnings

warnings.filterwarnings("ignore")
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
W = os.environ["PLACE_DIR"]
NET = os.environ.get("NET", W + "/.cache/got/place.npz")
s = open(W + "/real_data.py").read()
D = types.ModuleType("real_data")
D.__file__ = W + "/real_data.py"
sys.modules["real_data"] = D
exec(compile(s, "real_data.py", "exec"), D.__dict__)
import umap, numpy as np, pandas as pd
from scipy.sparse.csgraph import shortest_path
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import adjusted_rand_score

E = D.E
FAR = lambda Y: cdist(Y, Y) + 1e18 * np.eye(len(Y))  # distances, an observation is not its own neighbor


def outputs(X):
    """the output of every method, and the numbers of dimensions of PLACE and PCA"""
    n = len(X)
    Z = E.z01(X)
    r = D.fit(X, NET)
    U, l = E.pcs(Z)
    k = E.parallel(Z, l, np.random.default_rng(0))
    c = U[:, :50]
    D1 = cdist(Z, Z, "cityblock")
    O = {
        "PLACE": r.coordinates(r.d),
        "PLACE, visualization": r.visualization(),
        "PCA": U[:, :k],
        "MDS, Manhattan": E.mds(D1)[:, :2],
        "t-SNE": TSNE(2, init="pca", perplexity=min(30, (n - 1) / 3), random_state=0).fit_transform(c),
        "UMAP": umap.UMAP(random_state=0, n_jobs=1, n_neighbors=min(15, n - 1)).fit_transform(c),
        "KSE": E.kse(Z, 0.5)[:, 1:3],
        "No reduction": Z,
    }
    return {a: np.asarray(b, float) for a, b in O.items()}, dict(d=r.d, recovered=r.recovered, pca=k)


def clusters(out, kinds):
    R = []
    for kind in kinds.split(","):
        for i in range(D.COUNT[kind]):
            X, y, name, source = D.data(kind, i)
            O, e = outputs(X)
            for m, Y in O.items():
                c = KMeans(len(np.unique(y)), n_init=20, random_state=0).fit_predict(Y)
                R.append(dict(kind=kind, i=i, source=source, name=name, method=m, ari=adjusted_rand_score(y, c), **e))
            pd.DataFrame(R).to_csv(out, index=False)
            print(kind, i, flush=True)


def path_from_start(Y, y):
    """rank correlation between the time y and the length of the shortest path from the center of the first cells in the graph of the ten nearest neighbors"""
    A = cdist(Y, Y)
    n = len(Y)
    N = np.argsort(FAR(Y), 1)[:, :10]
    G = np.zeros((n, n))
    G[np.arange(n)[:, None], N] = A[np.arange(n)[:, None], N]
    first = np.where(y == 0)[0]
    root = first[A[np.ix_(first, first)].sum(1).argmin()]
    d = shortest_path(np.maximum(G, G.T), directed=False, indices=root)
    d = np.where(np.isfinite(d), d, 2 * d[np.isfinite(d)].max())
    return abs(spearmanr(d, y)[0])


def order(out):
    R = []
    X, y, name, _ = D.data("U", D.NAMES.index("time course"))
    O, e = outputs(X)
    R += [dict(data=name, item=0, method=m, value=path_from_start(Y, y), **e) for m, Y in O.items()]
    X, y, name, _ = D.data("U", D.NAMES.index("COIL20"))  # the 72 images of an object are ordered by the angle
    for k in range(20):
        x = X[y == k]
        x = x[:, x.std(0) > 1e-9]
        n = len(x)
        O, e = outputs(x)
        a = np.abs(np.arange(n)[:, None] - np.arange(n))
        a = np.minimum(a, n - a)
        T = [set(np.where((v > 0) & (v <= 5))[0]) for v in a]
        for m, Y in O.items():
            N = np.argsort(FAR(Y), 1)[:, :10]
            R.append(dict(data=name, item=k, method=m, value=np.mean([len(T[i] & set(N[i])) / 10 for i in range(n)]), **e))
        pd.DataFrame(R).to_csv(out, index=False)
        print(name, k, flush=True)


def energy(A, g, permutations):
    """number of permutations, including the identity, with a statistic that is at least as large as the observed one"""
    R = []
    for q in [g] + permutations:
        a, b = q == 1, q == 0
        R.append(2 * A[np.ix_(a, b)].mean() - A[np.ix_(a, a)].mean() - A[np.ix_(b, b)].mean())
    R = np.array(R)
    return (R[1:] >= R[0] - 1e-12).sum() + 1


def tests(out, size=15, repetitions=3):
    """null = 1: both samples are selected from the first group"""
    R = []
    for i in range(D.COUNT["R"]):
        X, y, name, source = D.data("R", i)
        for b in range(repetitions):
            for null in (0, 1):
                r = np.random.default_rng([48, i, b, null])
                first, second = np.where(y == 0)[0], np.where(y == 1)[0]
                if null:
                    if b > 0 or len(first) < 2 * size:
                        continue
                    I = r.permutation(first)[: 2 * size]
                else:
                    I = np.r_[r.permutation(first)[:size], r.permutation(second)[:size]]
                g = np.repeat([0, 1], [size, size])
                x = X[I]
                O, e = outputs(x[:, x.std(0) > 1e-12])
                Q = [r.permutation(g) for _ in range(199)]
                for m, Y in O.items():
                    p = energy(cdist(Y, Y), g, Q) / 200
                    R.append(dict(i=i, source=source, name=name, rep=b, null=null, method=m, pvalue=p, **e))
        pd.DataFrame(R).to_csv(out, index=False)
        print(i, flush=True)


if __name__ == "__main__":
    dict(clusters=clusters, order=order, tests=tests)[ARGS[0]](*ARGS[1:])
