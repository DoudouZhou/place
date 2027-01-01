"""Further competing methods for the simulation studies, on the data sets of mechanisms.py.

    python twelve_methods.py OUT TASKS PART PARTS          TASKS, joined by commas: M (18 mechanisms), F (two groups that differ in one feature), H (heavy tails), C (computed variables), X (the example of Section 1)

PCA of the squares, of the absolute values, of the variables together with their squares, and of the normal scores of the ranks; robust PCA (Candes et al. 2011); sparse PCA (Zou et al. 2006); SPASE (Hu, Ding, and Kang 2026), from the formulas in the paper.
With SET=graph: Isomap, LLE, densMAP, PHATE, and PaCMAP with their default parameters.  With SET=local: LocalMAP (Wang et al. 2025) with its default parameters.  With FOUR=1, task F is restricted to strength four and 100 variables.
The number of axes is selected by parallel analysis on the matrix that enters PCA, as for PCA itself."""

import os, sys, time, types, warnings

warnings.filterwarnings("ignore")
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
W = os.environ["PLACE_DIR"]
A = sys.argv[1:]
sys.argv = sys.argv[:1]
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import umap, numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from scipy.spatial.distance import cdist

s = open(W + "/mechanisms.py").read()
E = types.ModuleType("mechanisms")
E.__file__ = W + "/mechanisms.py"
exec(compile(s, "mechanisms.py", "exec"), E.__dict__)
z01 = E.z01


def axes(M, r):
    """principal component scores of the standardized columns with the number of axes from parallel analysis"""
    M = M[:, M.std(0) > 1e-9]
    Z = z01(M)
    Y, sv = E.pcs(Z)
    return Y[:, : E.parallel(M, sv, r)]


def pcp(M, steps=100, tol=1e-5):
    """robust PCA: low-rank part of M = L + S by the alternating direction method with the weight 1 / sqrt(max(n, p))"""
    n, p = M.shape
    lam = 1 / np.sqrt(max(n, p))
    mu = n * p / (4 * np.abs(M).sum())
    S = np.zeros_like(M)
    Y = np.zeros_like(M)
    f = np.linalg.norm(M)
    for _ in range(steps):
        U, d, V = np.linalg.svd(M - S + Y / mu, full_matrices=False)
        L = (U * np.maximum(d - 1 / mu, 0)) @ V
        T = M - L + Y / mu
        S = np.sign(T) * np.maximum(np.abs(T) - lam / mu, 0)
        R = M - L - S
        Y = Y + mu * R
        if np.linalg.norm(R) < tol * f:
            break
    return L


def sparse(Z, k, steps=60):
    """sparse PCA: k components by alternating regression and soft thresholding of the loadings (penalty 1, the default of scikit-learn)"""
    from sklearn.decomposition import SparsePCA

    return SparsePCA(k, alpha=1, max_iter=steps, tol=1e-4, method="cd", random_state=0).fit_transform(Z)


def haar(x):
    """orthonormal Haar coefficients of the rows, for any length"""
    x = np.array(x, float)
    out = []
    while x.shape[1] > 1:
        m = x.shape[1] // 2
        a, b = x[:, 0 : 2 * m : 2], x[:, 1 : 2 * m : 2]
        out.append((a - b) / np.sqrt(2))
        x = np.c_[(a + b) / np.sqrt(2), x[:, 2 * m :]]
    return np.concatenate([x] + out[::-1], 1)


def spase(Z, basis, tau=0.5, s=5, om=0.5):
    """projection on the coefficients with a large energy, then the kernel-spectral embedding with eigenvectors 2 and 3"""
    Y = haar(Z) if basis == "Haar" else np.array(Z)
    e = (Y**2).mean(0)
    o = np.sort(e)[::-1]
    noise = o[-min(s, len(o)) :].mean()
    k = e >= (1 + tau) * noise
    Y = Y[:, k] if k.sum() >= 1 else Y[:, [int(e.argmax())]]
    return E.kse(Y, om)[:, 1:3]


def run(k):
    X, G, g, name, value = E.make(k) if k[0] != "X" else example(k[3])
    X = X[:, X.std(0) > 1e-12]
    T = E.true(G)
    Z = z01(X)
    R = []
    q = lambda: np.random.default_rng(1)

    def put(method, f):
        t = time.time()
        try:
            Y = np.asarray(f(), float)
            R.append(
                dict(
                    task=k[0],
                    name=name,
                    value=value,
                    p=k[2],
                    rep=k[3],
                    method=method,
                    d=Y.shape[1],
                    seconds=time.time() - t,
                    **E.judge(Y=Y, g=g, **T),
                )
            )
        except Exception as e:
            R.append(dict(task=k[0], name=name, value=value, p=k[2], rep=k[3], method=method, error=repr(e)[:80]))

    if os.environ.get("SET") == "local":
        import pacmap

        put("LocalMAP", lambda: pacmap.LocalMAP(random_state=0).fit_transform(Z.astype(np.float32)))
        return R  # Wang et al. (2025), default parameters
    if (
        os.environ.get("SET") == "graph"
    ):  # the methods of the example in Section 1 that are not in the tables, with their default parameters
        from sklearn.manifold import Isomap, LocallyLinearEmbedding
        import phate, pacmap

        P = E.pcs(Z)[0][:, :50]
        put("Isomap", lambda: Isomap().fit_transform(P))
        put("LLE", lambda: LocallyLinearEmbedding(random_state=0).fit_transform(P))
        put("densMAP", lambda: umap.UMAP(random_state=0, n_jobs=1, densmap=True).fit_transform(P))
        put("PHATE", lambda: phate.PHATE(random_state=0, verbose=0, n_jobs=1).fit_transform(Z))
        put("PaCMAP", lambda: pacmap.PaCMAP(random_state=0).fit_transform(Z.astype(np.float32)))
        return R
    base = axes(X, q())
    put("PCA", lambda: base)
    put("PCA, squares", lambda: axes(Z**2, q()))
    put("PCA, absolute values", lambda: axes(np.abs(Z), q()))
    put("PCA, variables and squares", lambda: axes(np.c_[Z, z01(Z**2)], q()))
    put("PCA, ranks", lambda: axes(norm.ppf((np.apply_along_axis(rankdata, 0, X) - 0.5) / len(X)), q()))
    put("Robust PCA", lambda: E.pcs(pcp(Z))[0][:, : base.shape[1]])
    put("Sparse PCA", lambda: sparse(Z, base.shape[1]))
    put("SPASE, Haar", lambda: spase(Z, "Haar"))
    put("SPASE, variables", lambda: spase(X - X.mean(0), "variables"))
    return R


def example(b, n=200, p=100, ratio=2.0):
    """the data sets of the example in Section 1 (example_groups.py)"""
    r = np.random.default_rng([2026, 12, b])
    g = np.repeat([0, 1], n // 2)
    c = r.permutation(np.r_[np.ones(p // 2), -np.ones(p - p // 2)])
    s = np.where(g == 0, 1, -1)[:, None] * c
    return r.normal(size=(n, p)) * np.sqrt(np.where(s > 0, 2 * ratio, 2) / (1 + ratio)), None, g, "example", ratio


if __name__ == "__main__":
    out, tasks, part, parts = A[0], A[1].split(","), int(A[2]), int(A[3])
    E.lib()
    R = []
    t0 = time.time()
    K = sorted(
        [
            k
            for t in tasks
            for k in ([("X", 0, 100, b) for b in range(20)] if t == "X" else E.keys(t))
            if not (t == "F" and os.environ.get("FOUR") and (E.ST[k[1][1]] != 4 or k[2] != 100))
        ],
        key=lambda k: k[3],
    )[part::parts]
    for c, k in enumerate(K):
        R += run(k)
        if c % 20 == 19 or c + 1 == len(K):
            pd.DataFrame(R).to_csv(W + f"/.cache/{out}_{part}.csv", index=False)
            print(c + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
