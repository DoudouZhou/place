"""Simulation studies of Section 4.  The true positions are computed by the definition in Section 2.1 (tasks M and H), or the true groups are known (tasks F and C).

    python -I mechanisms.py rivals OUT WORKERS TASKS          competing methods, many settings each (processor only)
    python -I mechanisms.py place OUT WORKERS TASKS           PLACE

TASKS, joined by commas:  M  18 mechanisms, p = 100 and 500                                     F  two groups that differ in one feature, increasing strength
                          H  noise with heavy tails                                             C  variables computed from others
Every line of OUT_TASK.csv is one data set and one method.  The same data sets are used in both modes."""

import os, sys, time, warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
W = os.path.dirname(os.path.abspath(__file__))
MODE = sys.argv[1] if len(sys.argv) > 1 else ""
import numpy as np
from scipy.stats import norm, t as tdist, rankdata
from scipy.spatial.distance import cdist

umap = None


def lib():  # umap is imported before this folder is searched, because the folder contains a file with the name of one of its packages
    global umap
    if umap is None:
        import umap as u

        umap = u
        if W not in sys.path:
            sys.path.insert(0, W)


z01 = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-12)


def cloud(r, n, q):
    return (
        r.normal(size=(n, q))
        if r.random() < 0.5
        else r.normal(size=(int(r.integers(q + 1, q + 6)), q))[r.integers(0, q + 1, n)] + 0.25 * r.normal(size=(n, q))
    )


def lin(r, Z, p):
    return z01(z01(Z) @ r.normal(size=(Z.shape[1], p)))


def smooth(r, Z, p, h):
    Z = Z - Z.mean(0)
    Z = Z / np.sqrt((Z**2).sum(1).mean())
    return z01(np.cos(Z @ (r.normal(size=(Z.shape[1], 200)) / h) + r.uniform(0, 6.283, 200)) @ r.normal(size=(200, p)))


def gram(L, S=0.0):
    """matrix of the inner products of the positions for x_ij = L_ij + S_ij e_ij, scaled to trace n"""
    n, p = L.shape
    S = np.broadcast_to(np.asarray(S, float), L.shape)
    v = L.var(0) + (S**2).mean(0)
    k = v > 1e-12
    L, S = L[:, k] / np.sqrt(v[k]), S[:, k] / np.sqrt(v[k])
    G = L @ L.T + S @ S.T
    G = G - G.mean(0)
    G = G - G.mean(1)[:, None]
    return G * n / np.trace(G)


# ---------------------------------------------------------------- task M: name, covered by the training distribution or not, function(r, n, p) -> data, inner products of the true positions
M = {}


def m(name, inside):
    def f(g):
        M[name] = (inside, g)
        return g

    return f


def add(r, F, s, E=None):
    n, p = F.shape
    s = np.broadcast_to(np.asarray(s, float), (p,))
    L = np.sqrt(1 - s) * F
    return L + np.sqrt(s) * (r.normal(size=(n, p)) if E is None else E), gram(L, np.sqrt(s) * np.ones((n, p)))


@m("Linear, little noise", True)
def _(r, n, p):
    return add(r, lin(r, cloud(r, n, int(r.integers(1, 4))), p), r.uniform(0.01, 0.2))


@m("Linear, much noise", True)
def _(r, n, p):
    return add(r, lin(r, cloud(r, n, int(r.integers(1, 4))), p), r.uniform(0.7, 0.9))


@m("Few informative variables", True)
def _(r, n, p):
    a = np.ones(p)
    a[: max(4, p // 20)] = 0.1
    return add(r, lin(r, cloud(r, n, 2), p), a)


@m("Local responses", True)
def _(r, n, p):
    q = int(r.integers(1, 3))
    Z = r.uniform(-1, 1, (n, q))
    c = r.uniform(-1.1, 1.1, (p, q))
    h = r.uniform(0.12, 0.4)
    L = np.exp(-((Z[:, None] - c[None]) ** 2).sum(-1) / (2 * h * h))
    s = r.uniform(0.05, 0.4)
    return L + s * r.normal(size=(n, p)), gram(L, s)


@m("Rapidly varying responses", True)
def _(r, n, p):
    Z = r.uniform(-1, 1, (n, int(r.integers(1, 3))))
    return add(r, smooth(r, Z, p, r.uniform(0.15, 0.35)), r.uniform(0.1, 0.5))


@m("Rotating object", False)
def _(r, n, p):
    t = r.uniform(0, 6.283, n)
    k = r.integers(1, 6, p)
    return add(r, z01(np.cos(k * t[:, None] + r.uniform(0, 6.283, p))), r.uniform(0.1, 0.6))


@m("Random walk", True)
def _(r, n, p):
    Z = z01(np.cumsum(r.normal(size=(n, int(r.integers(1, 4)))), 0))
    return add(r, lin(r, Z, p) if r.random() < 0.5 else smooth(r, Z, p, 0.8), r.uniform(0.2, 0.7))


@m("Rare groups", True)
def _(r, n, p):
    g = np.zeros(n, int)
    g[: int(0.03 * n)] = 1
    g[int(0.03 * n) : int(0.06 * n)] = 2
    C = r.normal(size=(3, 3)) * 2
    return add(r, lin(r, C[g] + 0.3 * r.normal(size=(n, 3)), p), r.uniform(0.3, 0.7))


@m("Causal dependence among variables", False)
def _(r, n, p):
    Z = z01(cloud(r, n, int(r.integers(1, 4))))
    s = r.uniform(0.1, 0.6)
    f = [np.tanh, lambda u: u, np.abs, np.sin, lambda u: np.maximum(u, 0), lambda u: u**2, np.sign]
    X = np.empty((n, p))
    L = np.empty((n, p))
    for j in range(p):  # a variable depends on the position, on up to two earlier variables, or on both
        a = r.random() < 0.6 or j < 3
        pa = r.choice(j, min(j, int(r.integers(1, 3))), False) if j and (not a or r.random() < 0.5) else []
        v = (Z @ r.normal(size=Z.shape[1]) if a else 0) + (X[:, pa] @ r.normal(size=len(pa)) if len(pa) else 0)
        L[:, j] = (
            np.sqrt(1 - s)
            * z01(f[int(r.integers(7))](z01(np.asarray(v)[:, None])[:, 0] * r.uniform(0.5, 2))[:, None])[:, 0]
        )
        X[:, j] = L[:, j] + np.sqrt(s) * r.normal(size=n)
    return X, gram(L, np.sqrt(s))


@m("Noise shared by groups of variables", True)
def _(r, n, p):
    F = lin(r, cloud(r, n, 2), p)
    k = int(r.integers(4, 9))
    u = r.normal(size=(n, p // k + 1))[:, np.arange(p) // k]
    s = r.uniform(0.4, 0.7)
    L = np.sqrt(1 - s) * F + np.sqrt(0.8 * s) * u
    return L + np.sqrt(0.2 * s) * r.normal(size=(n, p)), gram(L, np.sqrt(0.2 * s))


@m("Outliers", True)
def _(r, n, p):
    X, G = add(r, lin(r, cloud(r, n, int(r.integers(1, 4))), p), r.uniform(0.2, 0.6))
    return np.where(r.random((n, p)) < 0.02, X * r.uniform(10, 30), X), G


@m("Heavy-tailed noise", False)
def _(r, n, p):
    F = lin(r, cloud(r, n, int(r.integers(1, 4))), p)
    return F + r.uniform(0.2, 0.6) * r.standard_t(1.5, (n, p)), gram(F)


@m("Categorical variables", True)
def _(r, n, p):  # questions with three to six possible answers and one variable for each answer
    F = z01(cloud(r, n, 2))
    X, L = [], []
    while sum(x.shape[1] for x in X) < p:
        k = int(r.integers(3, 7))
        l = F @ r.normal(size=(2, k)) * 1.5
        X.append(np.eye(k)[(l + r.normal(size=k) + r.gumbel(size=(n, k))).argmax(1)])
        L.append(l)
    return np.hstack(X)[:, :p], gram(np.hstack(L)[:, :p], np.pi / 6**0.5)


@m("Compositional data", True)
def _(r, n, p):
    F = lin(r, cloud(r, n, 2), p)
    s = r.uniform(0.2, 0.8)
    e = np.exp(1.2 * F + 1.5 * r.normal(size=p) + s * r.normal(size=(n, p)))
    return e / e.sum(1, keepdims=True), gram(1.2 * F, s)


@m("Products of factors", False)
def _(r, n, p):
    Z = r.normal(size=(n, 3))
    a, b = r.integers(0, 3, p), r.integers(0, 3, p)
    return add(r, z01(Z[:, a] * Z[:, b] * r.choice([-1, 1], p)), r.uniform(0.1, 0.5))


@m("Missing values", True)
def _(r, n, p):
    X, G = add(r, lin(r, cloud(r, n, int(r.integers(1, 4))), p), r.uniform(0.2, 0.5))
    X[r.random((n, p)) < 0.2] = 0.0
    return X, G


@m("Observation-specific scale", False)
def _(r, n, p):
    F = lin(r, cloud(r, n, int(r.integers(1, 4))), p) + r.uniform(1, 3) * np.abs(r.normal(size=p))
    s = r.uniform(0.3, 0.8)
    c = np.exp(r.uniform(0.2, 0.6) * r.normal(size=(n, 1)))
    return (F + s * r.normal(size=(n, p))) * c, gram(F * c, s * c)


@m("Two scales", True)
def _(r, n, p):
    g = r.integers(0, 4, n)
    C = r.normal(size=(4, 2)) * 4
    t = r.uniform(-1, 1, n)
    F = lin(r, C[g], p)
    H = smooth(r, t[:, None], p, 0.5)
    return add(r, np.where(r.random(p) < 0.7, F, H), r.uniform(0.1, 0.5))


# ---------------------------------------------------------------- task F: two groups that differ in one feature.  strength: multiple of the information in p variables at which the likelihood ratio has an AUC of 0.99
def feature(r, kind, n, p, strength):
    g = np.repeat([0, 1], n // 2)
    s = np.where(g == 0, 1, -1)[:, None]
    c = r.permutation(np.r_[np.ones(p // 2), -np.ones(p - p // 2)])
    k = np.sqrt(strength * 100 / p)  # an effect of size k in every variable has the same total information for every p
    if kind == "mean":
        X = s * c * 0.33 / 2 * k + r.normal(size=(n, p))
    if kind == "variance":
        h = np.tanh(k * np.arctanh(0.24))
        X = r.normal(size=(n, p)) * np.where(s * c > 0, np.sqrt(1 + h), np.sqrt(1 - h))
    if kind == "skewness":
        a = 4 / (0.41 * k) ** 2
        X = s * c * (r.gamma(a, size=(n, p)) - a) / np.sqrt(a)
    if (
        kind == "dependence"
    ):  # five factors in each group; the information grows with the square of the correlations and with the number of pairs of variables
        w = min(0.17 * np.sqrt(strength) * 100 / p, 0.9)
        X = np.zeros((n, p))
        for l in (0, 1):
            B = r.normal(size=(p, 5))
            B *= np.sqrt(w / (B**2).sum(1, keepdims=True))
            q = g == l
            X[q] = r.normal(size=(q.sum(), 5)) @ B.T + np.sqrt(1 - w) * r.normal(size=(q.sum(), p))
    return X, g


# ---------------------------------------------------------------- task H: the quartiles of the noise are the same for all degrees of freedom
def tails(r, n, p, df):
    F = lin(r, cloud(r, n, int(r.integers(1, 4))), p)
    s = 0.7 * norm.ppf(0.75) / (norm.ppf(0.75) if np.isinf(df) else tdist.ppf(0.75, df))
    U = r.random((n, p))
    return F + s * (norm.ppf(U) if np.isinf(df) else tdist.ppf(U, df)), gram(F)


# ---------------------------------------------------------------- task C: five groups, variables computed from others
def calculated(t, c, n=200, p=100):
    r = np.random.default_rng(100 + t)
    use = int(0.4 * p)
    sig = 2.5 if c in "de" else 0.8
    g = r.integers(0, 5, n)
    Z = z01(r.normal(size=(5, 3))[g] + 0.3 * r.normal(size=(n, 3)))
    B = np.zeros((3, p))
    B[:, :use] = r.normal(size=(3, use)) * sig / np.sqrt(3)
    X = (Z @ B + r.normal(size=(n, p)))[:, r.permutation(p)]
    if c == "b":
        Y = z01(X[:, r.choice(p, 5, replace=False)])
        O = [
            (lambda i, j, e: (Y[:, i] + 6) / (Y[:, j] + 6) ** e)(*r.choice(5, 2, replace=False), r.choice([1, 2]))
            for _ in range(100)
        ]
        X = np.c_[X, np.array(O).T]
    if c == "c":
        X = np.c_[X, z01(X[:, r.choice(p, 10, replace=False)]) @ r.normal(size=(10, 100))]
    if c == "e":
        X = np.c_[X, X[:, r.choice(r.choice(p, 5, replace=False), 100)]]
    return X[:, r.permutation(X.shape[1])], g


# ---------------------------------------------------------------- the data sets
NAMES = [None] + list(M)
DF = [1.0, 1.5, 2.0, 3.0, 5.0, np.inf]
ST = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
FE = ["mean", "variance", "skewness", "dependence"]  # the numbers 1 to 18 of the mechanisms are part of the seeds


def keys(task):
    few = int(os.environ.get("REPS", 0))
    L = keys_(task)
    L = [k for k in L if k[3] < few] if few else L
    only = os.environ.get("ONLY")
    return [k for k in L if NAMES[k[1]] == only] if only and task == "M" else L


def keys_(task):
    if task == "M":
        return [("M", i, p, b) for p in (100, 500) for i in range(1, len(NAMES)) for b in range(20)]
    if task == "F":
        return [("F", (i, s), p, b) for p in (100, 500) for s in range(len(ST)) for i in range(4) for b in range(40)]
    if task == "H":
        return [("H", i, 100, b) for i in range(len(DF)) for b in range(40)]
    if task == "C":
        return [("C", c, 100, b) for c in "abcde" for b in range(40)]


def make(k):
    """data set, inner products of the true positions or None, groups or None, name, value"""
    t, i, p, b = k
    lib()
    if t == "M":
        X, G = M[NAMES[i]][1](np.random.default_rng([33, i, p, b]), 200, p)
        j = np.random.default_rng([34, b]).permutation(X.shape[1])
        return X[:, j], G, None, NAMES[i], 0.0
    if t == "F":
        X, g = feature(np.random.default_rng([35, i[0], i[1], p, b]), FE[i[0]], 200, p, ST[i[1]])
        return X, None, g, FE[i[0]], ST[i[1]]
    if t == "H":
        X, G = tails(np.random.default_rng([36, b]), 200, p, DF[i])
        return X, G, None, "t", DF[i]  # the same signal for all degrees of freedom
    if t == "C":
        X, g = calculated(b, i)
        return X, None, g, i, 0.0


# ---------------------------------------------------------------- measures
def near(D, k):
    D = D.copy()
    np.fill_diagonal(D, np.inf)
    return np.argpartition(D, k, 1)[:, :k]


def judge(D=None, Y=None, G=None, g=None, Tn=None, Zt=None):
    o = {}
    D = cdist(Y, Y) if D is None else D
    if G is not None:
        o["near"] = float(np.mean([len(np.intersect1d(a, b)) / 20 for a, b in zip(near(D, 20), Tn)]))
        if Y is not None:
            Y = Y - Y.mean(0)
            o["rho2"] = float(
                np.linalg.svd(Y.T @ Zt, compute_uv=False).sum() ** 2 / ((Y**2).sum() * (Zt**2).sum() + 1e-12)
            )
    else:
        a = near(D, 10)
        o["same"] = float((g[a] == g[:, None]).mean())
        if g.max() == 1:
            s = g[a].mean(1)
            x, y = s[g == 1], s[g == 0]
            o["auc"] = float((x[:, None] > y).mean() + 0.5 * (x[:, None] == y).mean())
    return o


def true(G):
    if G is None:
        return {}
    d = np.diag(G)
    w, V = np.linalg.eigh(G)
    k = w > 1e-9 * w[-1]
    return dict(G=G, Tn=near(np.maximum(d[:, None] + d - 2 * G, 0), 20), Zt=V[:, k] * np.sqrt(w[k]))


# ---------------------------------------------------------------- the competing methods.  "default" marks the setting that a user obtains without a choice
def pcs(X):
    U, s, _ = np.linalg.svd(X - X.mean(0), full_matrices=False)
    return U * s, s


def parallel(X, s, r):
    N = np.array(
        [np.linalg.svd(z01(np.column_stack([r.permutation(c) for c in X.T])), compute_uv=False) for _ in range(20)]
    )
    k = s > np.quantile(N, 0.95, 0)
    return max(1, int(np.argmin(k)) if not k.all() else len(k))  # Horn (1965)


def mds(D):
    n = len(D)
    J = np.eye(n) - 1 / n
    w, V = np.linalg.eigh(-J @ (D**2) @ J / 2)
    return V[:, ::-1] * np.sqrt(np.maximum(w[::-1], 0))


def kse(X, om):
    D = cdist(X, X, "sqeuclidean")
    h = np.quantile(D[np.triu_indices(len(X), 1)], om)
    w, V = np.linalg.eigh(np.exp(-D / h) / len(X))
    return V[:, ::-1] * w[::-1]  # Ding and Ma (2023)


def meta(X):  # Ma, Sun, and Zou (2023), from the formulas in the paper
    from sklearn.manifold import MDS, Isomap, SpectralEmbedding, TSNE, LocallyLinearEmbedding
    from sklearn.decomposition import KernelPCA

    C = pcs(X)[0][:, :50]
    g = 1 / np.median(cdist(C, C, "sqeuclidean")[np.triu_indices(len(C), 1)])
    T = lambda q: TSNE(2, perplexity=q, init="pca", random_state=0).fit_transform(C)
    U = lambda k: umap.UMAP(random_state=0, n_neighbors=k, n_jobs=1).fit_transform(C)
    f = [
        lambda: C[:, :2],
        lambda: MDS(2, random_state=0, n_init=1, max_iter=100).fit_transform(C),
        lambda: Isomap(n_neighbors=15).fit_transform(C),
        lambda: LocallyLinearEmbedding(n_neighbors=15, random_state=0).fit_transform(C),
        lambda: SpectralEmbedding(2, n_neighbors=15, affinity="nearest_neighbors", random_state=0).fit_transform(C),
        lambda: KernelPCA(2, kernel="rbf", gamma=g).fit_transform(C),
        lambda: KernelPCA(2, kernel="rbf", gamma=4 * g).fit_transform(C),
        lambda: T(30),
        lambda: T(10),
        lambda: U(15),
        lambda: U(30),
    ]
    D = []
    for h in f:
        try:
            Y = np.asarray(h(), float)
            if np.isfinite(Y).all():
                d = cdist(Y, Y)
                D.append(d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12))
        except Exception:
            pass
    D = np.array(D)
    A = np.empty(D.shape[1:])
    for i in range(len(A)):
        G = D[:, i] @ D[:, i].T
        s = np.abs(np.linalg.eigh(G)[1][:, -1])
        A[i] = s @ D[:, i] / s.sum()
    A = (A + A.T) / 2
    np.fill_diagonal(A, 0)
    return umap.UMAP(random_state=0, n_neighbors=15, metric="precomputed", n_jobs=1).fit_transform(A)


def rivals(k):
    from sklearn.manifold import TSNE

    X, G, g, name, value = make(k)
    X = X[:, X.std(0) > 1e-12]
    T = true(G)
    R = []
    t0 = time.time()
    r = np.random.default_rng(1)

    def put(method, setting, default, **a):
        try:
            R.append(
                dict(
                    task=k[0],
                    name=name,
                    value=value,
                    p=k[2],
                    rep=k[3],
                    method=method,
                    setting=setting,
                    default=default,
                    **judge(g=g, **a, **T),
                )
            )
        except Exception as e:
            R.append(
                dict(
                    task=k[0],
                    name=name,
                    value=value,
                    p=k[2],
                    rep=k[3],
                    method=method,
                    setting=setting,
                    default=default,
                    error=repr(e)[:80],
                )
            )

    Z = z01(X)
    A = dict(standardized=pcs(Z), original=pcs(X))
    pa = parallel(X, A["standardized"][1], r)
    C1 = cdist(Z, Z, "cityblock")
    Q = mds(C1)
    for v, (C, s) in A.items():
        for d in (1, 2, 3, 5, 10, 20, 50):
            put("PCA", f"{v}, {d}", False, Y=C[:, :d])
        put("Euclidean distance", v, v == "standardized", D=cdist(C, C))
        for q in (5, 15, 30, 50):
            put(
                "t-SNE",
                f"{v}, {q}",
                v == "standardized" and q == 30,
                Y=TSNE(2, perplexity=q, init="pca", random_state=0).fit_transform(C[:, :50]).astype(float),
            )
            put(
                "UMAP",
                f"{v}, {q}",
                v == "standardized" and q == 15,
                Y=umap.UMAP(random_state=0, n_neighbors=q, n_jobs=1).fit_transform(C[:, :50]).astype(float),
            )
    put("PCA", f"standardized, parallel analysis", True, Y=A["standardized"][0][:, :pa])
    R[-1]["d"] = pa
    put("Manhattan distance", "standardized", True, D=C1)
    for d in (2, 3, 5, 10, 20):
        put("MDS, Manhattan", f"standardized, {d}", d == 2, Y=Q[:, :d])
    for q in (5, 15, 30, 50):
        put(
            "t-SNE, Manhattan",
            f"standardized, {q}",
            q == 30,
            Y=TSNE(2, perplexity=q, metric="precomputed", init=Q[:, :2] / Q[:, 0].std() * 1e-4, random_state=0)
            .fit_transform(C1)
            .astype(float),
        )
        put(
            "UMAP, Manhattan",
            f"standardized, {q}",
            q == 15,
            Y=umap.UMAP(random_state=0, n_neighbors=q, metric="manhattan", n_jobs=1).fit_transform(Z).astype(float),
        )
    for om in (0.25, 0.5, 0.75):
        E = kse(Z, om)
        for a in (3, 5, 10):
            put(
                "Kernel-spectral embedding",
                f"standardized, {om}, eigenvectors 2 to {a}",
                om == 0.5 and a == 3,
                Y=E[:, 1:a],
            )
    put("Meta-visualization", "standardized", True, Y=meta(Z).astype(float))
    if k[0] == "C":  # one of two variables with a large correlation is removed before t-SNE
        S = np.abs(np.corrcoef(Z.T))
        for c in (0.9, 0.7, 0.5):
            keep = []
            for j in range(Z.shape[1]):
                if not keep or S[j, keep].max() < c:
                    keep.append(j)
            put(
                "t-SNE after removal",
                f"standardized, {c}",
                False,
                Y=TSNE(2, init="pca", random_state=0).fit_transform(pcs(Z[:, keep])[0][:, :50]).astype(float),
            )
            R[-1]["d"] = len(keep)
    R[-1]["seconds"] = time.time() - t0
    return R


# ---------------------------------------------------------------- PLACE
def draw(k):
    """measures of PLACE for one data set"""
    sys.path.append(os.environ["PLACE_DIR"] + "/place")
    import place

    X, G, g, name, value = make(k)
    T = true(G)
    n = len(X)
    R = []
    res = place.fit(X[:, X.std(0) > 1e-12])
    Y = res.coordinates(n)
    l = np.sqrt((Y**2).sum(0))
    err = res.error
    V = Y / np.where(l > 1e-12, l, np.inf)
    base = dict(task=k[0], name=name, value=value, p=k[2], rep=k[3], n=n, net=0, recovered=res.recovered, d=res.d)
    q = Y[:, np.abs(Y).max(0) > 1e-9] if (np.abs(Y).max(0) > 1e-9).any() else Y[:, :1]
    if G is not None:
        w, U = np.linalg.eigh(G)
        t = (U * np.sqrt(np.maximum(w, 0))) @ U.T
        S = (V * l) @ V.T
        e = ((S - t) ** 2).sum(1)
        base.update(
            true=1 - e.sum() / n,
            errors=float(np.corrcoef(rankdata(e), rankdata(err))[0, 1]),
            error_mean=float(err.mean()),
        )
    for method, y in dict(
        [("coordinates", q), ("suggested number", Y[:, : res.d]), ("two coordinates", Y[:, :2])]
        + [("visualization", res.visualization())]
    ).items():
        R.append(dict(base, method=method, **judge(Y=y, g=g, **T)))
    return R


def main():
    import pandas as pd, multiprocessing as mp

    out, workers, tasks = sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        for task in tasks:
            K = keys(task)
            t0 = time.time()
            R = []
            if MODE == "rivals":
                for i, q in enumerate(pool.imap_unordered(rivals, K)):
                    R += q
                    if i % 40 == 39:
                        pd.DataFrame(R).to_csv(f"{out}_{task}.csv", index=False)
                        print(task, i + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
            else:
                for i, q in enumerate(pool.imap_unordered(draw, K)):
                    R += q
                    if i % 40 == 39:
                        print(task, i + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
            pd.DataFrame(R).to_csv(f"{out}_{task}.csv", index=False)
            print(task, "finished, %.0f s" % (time.time() - t0), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
