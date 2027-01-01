"""The example of the introduction: two groups of 100 observations that differ only in the variances of the variables.
python -I example_groups.py rivals OUT.npz RATIO P [REPS]            existing methods with their default settings, and the versions with the Manhattan distance
python -I example_groups.py place OUT.npz RATIO P NET.npz [REPS]     PLACE"""

import os, sys, types, time, warnings

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[k] = "1"
warnings.filterwarnings("ignore")
W = os.environ.get("PLACE_DIR", ".")
sys.path = [p for p in sys.path if os.path.realpath(p or os.getcwd()) not in (W, W + "/.cache/fig")]
import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import cdist, pdist
from scipy.stats import norm

MODE, OUT, RATIO, P = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
NETF = sys.argv[5] if MODE == "place" else None
REPS = int(sys.argv[6 if MODE == "place" else 5]) if len(sys.argv) > (6 if MODE == "place" else 5) else 5
z01 = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-12)


def make(rep, n=200, p=P):
    r = np.random.default_rng([2026, 12, rep])
    g = np.repeat([0, 1], n // 2)
    c = r.permutation(np.r_[np.ones(p // 2), -np.ones(p - p // 2)])
    s = np.where(g == 0, 1, -1)[:, None] * c
    return r.normal(size=(n, p)) * np.sqrt(np.where(s > 0, 2 * RATIO, 2) / (1 + RATIO)), g, c


def auc(Y, g, k=10):
    d = cdist(Y, Y)
    np.fill_diagonal(d, np.inf)
    return roc_auc_score(g, g[np.argsort(d, 1)[:, :k]].mean(1))


def lr(X, g, c):
    v = np.where(np.where(g == 0, 1, -1)[:, None] * c > 0, 2 * RATIO, 2) / (1 + RATIO)
    a, b = np.where(c > 0, 2 * RATIO, 2) / (1 + RATIO), np.where(c > 0, 2, 2 * RATIO) / (1 + RATIO)
    l = (norm.logpdf(X, scale=np.sqrt(b)) - norm.logpdf(X, scale=np.sqrt(a))).sum(1)
    return roc_auc_score(g, l)


if MODE == "rivals":
    import umap, pacmap, phate
    from sklearn.manifold import TSNE, MDS, Isomap, LocallyLinearEmbedding, SpectralEmbedding
    from sklearn.decomposition import PCA, KernelPCA

    q = types.SimpleNamespace(
        tsne=lambda X: TSNE(2, perplexity=min(30, (len(X) - 1) // 3), init="pca", random_state=0).fit_transform(X)
    )
    src = open(W + "/.cache/meta_visualization_ma.py").read()
    src = src[src.index("def meta") : src.index("def go(")]
    exec(src.replace("k = min(50, n - 1, X.shape[1])", "k = min(n - 1, X.shape[1])") if os.environ.get("ALL") else src)

    def kse(X, om=0.5, idx=(1, 2)):
        d = cdist(X, X) ** 2
        h = np.quantile(d[np.triu_indices(len(X), 1)], om)
        w, V = np.linalg.eigh(np.exp(-d / h) / len(X))
        w = w[::-1]
        V = V[:, ::-1]
        return V[:, idx] * w[list(idx)]

    def cmds(D, d=2):
        n = len(D)
        B = D**2
        B = -(B - B.mean(0) - B.mean(1)[:, None] + B.mean()) / 2
        w, V = np.linalg.eigh(B)
        return V[:, ::-1][:, :d] * np.sqrt(np.maximum(w[::-1][:d], 0))

    def maps(X):
        X = z01(X)
        T = X if os.environ.get("ALL") else PCA(50, random_state=0).fit_transform(X)
        D1 = cdist(X, X, "cityblock")
        Q = cmds(D1)
        return {
            "PCA": PCA(2, random_state=0).fit_transform(X),
            "MDS": MDS(2, random_state=0).fit_transform(T),
            "Isomap": Isomap().fit_transform(T),
            "LLE": LocallyLinearEmbedding(random_state=0).fit_transform(T),
            "Kernel-spectral": kse(X),
            "t-SNE": TSNE(2, random_state=0).fit_transform(T),
            "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(T),
            "densMAP": umap.UMAP(random_state=0, n_jobs=1, densmap=True).fit_transform(T),
            "PHATE": phate.PHATE(random_state=0, verbose=0).fit_transform(X),
            "PaCMAP": pacmap.PaCMAP(random_state=0).fit_transform(X.astype(np.float32)),
            "Meta-visualization": np.asarray(meta(X), float)[:, :2],
            "MDS (Manhattan)": Q,
            "t-SNE (Manhattan)": TSNE(
                2, metric="precomputed", init=Q / Q[:, 0].std() * 1e-4, random_state=0
            ).fit_transform(D1),
            "UMAP (Manhattan)": umap.UMAP(random_state=0, n_jobs=1, metric="manhattan").fit_transform(X),
        }

else:
    import importlib.util as iu

    s = iu.spec_from_file_location("place_", W + "/place/place.py")
    L = iu.module_from_spec(s)
    sys.modules["place_"] = L
    s.loader.exec_module(L)

    def maps(X):
        f = L.fit(X, path=NETF)
        print("   d", f.d, "recovered %.2f" % f.recovered, flush=True)
        return {"PLACE": f.map(), "PLACE, coordinates": f.position(2), "PLACE, all axes": f.position(len(X) - 1)}


t0 = time.time()
R = []
S = {}
for rep in range(REPS):
    X, g, c = make(rep)
    M = {k: np.asarray(v, float) for k, v in maps(X).items()}
    R.append({**{k: auc(v, g) for k, v in M.items()}, "likelihood ratio": lr(X, g, c)})
    S.update({f"{rep}|{k}": v.astype(np.float32) for k, v in M.items()})
    S["g"] = g
    print(rep, {k: round(float(v), 2) for k, v in R[-1].items()}, "%.0f s" % (time.time() - t0), flush=True)
    np.savez_compressed(OUT, names=np.array(list(R[0])), auc=np.array([[r[k] for k in R[0]] for r in R]), **S)
print("mean", {k: round(float(np.mean([r[k] for r in R])), 2) for k in R[0]}, flush=True)
