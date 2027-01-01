"""Latent positions that affect only the standard deviations of the variables.   python standard_deviations.py rivals WORKERS OUT.csv     python standard_deviations.py place WORKERS OUT.csv NET.npz
200 observations with q normal factors, p variables with mean zero, log standard deviation of a variable = 0.4 * (random linear function of the factors with variance one).  Measures of mechanisms.py.
"""

import os, sys, time, types, warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
W = os.path.dirname(os.path.abspath(__file__))
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import umap, numpy as np, pandas as pd
from scipy.spatial.distance import cdist

s = open(W + "/mechanisms.py").read()
a = 'MODE = sys.argv[1] if len(sys.argv) > 1 else ""'
assert a in s
E = types.ModuleType("mechanisms")
E.__file__ = W + "/mechanisms.py"
sys.modules["mechanisms"] = E
exec(compile(s.replace(a, 'MODE = ""'), "mechanisms.py", "exec"), E.__dict__)
E.umap = umap


def data(q, p, b, n=200, amp=0.4):
    r = np.random.default_rng([88, q, p, b])
    Z = r.normal(size=(n, q))
    S = np.exp(amp * E.z01(Z @ r.normal(size=(q, p))))
    X = S * r.normal(size=(n, p))
    A = S / np.sqrt((S**2).mean(0))
    A = A - A.mean(0)
    G = A @ A.T
    return X, G * n / np.trace(G)


def job(a):
    q, p, b, net = a
    X, G = data(q, p, b)
    T = E.true(G)
    R = []
    t = time.time()
    put = lambda m, y: R.append(dict(q=q, p=p, rep=b, method=m, **E.judge(Y=np.asarray(y, float), **T)))
    if net:
        sys.path.append(W + "/place")
        import place

        f = place.fit(X, path=net)
        Y = np.asarray(f.position(len(X) - 1), float)
        w, U = np.linalg.eigh(G)
        t0 = (U * np.sqrt(np.maximum(w, 0))) @ U.T
        V, l, _ = np.linalg.svd(Y, full_matrices=False)
        put("PLACE, coordinates", Y[:, np.abs(Y).max(0) > 1e-9])
        put("PLACE, visualization", f.map())
        [x.update(recovered=f.recovered, true=1 - (((V * l) @ V.T - t0) ** 2).sum() / len(X)) for x in R]
    else:
        from sklearn.manifold import TSNE

        Z = E.z01(X)
        C, s_ = E.pcs(Z)
        D1 = cdist(Z, Z, "cityblock")
        Q = E.mds(D1)
        k = E.parallel(X, s_, np.random.default_rng(1))
        u = lambda M, **o: umap.UMAP(random_state=0, n_neighbors=15, n_jobs=1, **o).fit_transform(M)
        put("PCA", C[:, :k])
        put("MDS, Manhattan", Q[:, :2])
        put("t-SNE", TSNE(2, init="pca", random_state=0).fit_transform(C[:, :50]))
        put(
            "t-SNE, Manhattan",
            TSNE(2, metric="precomputed", init=Q[:, :2] / Q[:, 0].std() * 1e-4, random_state=0).fit_transform(D1),
        )
        put("UMAP", u(C[:, :50]))
        put("UMAP, Manhattan", u(Z, metric="manhattan"))
        put("KSE", E.kse(Z, 0.5)[:, 1:3])
        put("Meta", E.meta(Z))
    return R


if __name__ == "__main__":
    import multiprocessing as mp

    net = sys.argv[4] if sys.argv[1] == "place" else None
    J = [(q, p, b, net) for b in range(int(os.environ.get("REPS", 20))) for p in (100, 500) for q in (1, 2, 4)]
    R = []
    t = time.time()
    with mp.get_context("spawn").Pool(int(sys.argv[2])) as pool:
        for i, x in enumerate(pool.imap_unordered(job, J)):
            R += x
            if i % 30 == 29 or i == len(J) - 1:
                pd.DataFrame(R).to_csv(sys.argv[3], index=False)
                print(i + 1, "of", len(J), "%.0f s" % (time.time() - t), flush=True)
    d = pd.DataFrame(R)
    print(d.pivot_table(index=["p", "q"], columns="method", values="near").round(3).to_string())
    print(d.pivot_table(index=["p", "q"], columns="method", values="rho2").round(3).to_string())
