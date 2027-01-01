"""Real data with computed variables.  To each of the data sets of Section 5.1 we add variables that are computed from three of its own variables, and we predict the outcome from the coordinates before and after.

    python real_computed.py OUT.csv PART PARTS M METHODS       M: number of added variables; METHODS: all, or fast (PCA, MDS, KSE, PLACE and two-dimensional t-SNE and UMAP)
The added variables are ratios (z + 6) / (z' + 6) or weighted sums a z + b z' + c z'' of the three standardized variables, each with probability 1/2, as in Section 4.5.
"""

import os, sys, time

W = os.environ["PLACE_DIR"]
A = sys.argv[1:]
sys.argv = sys.argv[:1]
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import numba, umap, numpy as np, pandas as pd
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist

src = open(W + "/real_data.py").read().split('if __name__ == "__main__":')[0]
g = dict(__name__="real_data", __file__=W + "/real_data.py")
exec(compile(src, W + "/real_data.py", "exec"), g)
E = g["E"]
E.umap = umap
NET = W + "/.cache/got/place.npz"


def add(X, m, r):
    Z = E.z01(X)
    u = np.array([len(np.unique(c)) for c in X.T])
    o = np.flatnonzero(u > 10)
    o = o if len(o) >= 3 else np.argsort(-u)[: max(3, len(o))]
    B = np.clip(Z[:, r.choice(o, min(3, len(o)), replace=False)], -5, 5)
    Q = []
    k = B.shape[1]
    for _ in range(m):
        if r.random() < 0.5:
            i, j = r.choice(k, 2, replace=False)
            Q.append((B[:, i] + 6) / (B[:, j] + 6))
        else:
            Q.append(B @ r.normal(size=k))
    return np.c_[X, np.array(Q).T]


def outputs(X, fast):
    Z = E.z01(X)
    O = {}
    C = E.pcs(Z)[0][:, :50]
    D1 = cdist(Z, Z, "cityblock")
    Q = E.mds(D1)
    K = E.kse(Z, 0.5)
    r = g["fit"](X, NET)
    n = len(X)
    per = min(30, (n - 1) / 3)
    for d in (2, 5, 10):
        O["PCA", d] = C[:, :d]
        O["MDS", d] = Q[:, :d]
        O["KSE", d] = K[:, 1 : d + 1]
        O["PLACE", d] = r.position(d)
        if d == 2 or not fast:
            O["t-SNE", d] = (
                TSNE(
                    d, perplexity=per, random_state=0, init="pca", method="barnes_hut" if d < 4 else "exact"
                ).fit_transform(C)
                if C.shape[1] >= d
                else C
            )
            O["UMAP", d] = umap.UMAP(n_components=d, random_state=0, n_jobs=1).fit_transform(C)
    O["No reduction", 0] = Z
    return O, r


if __name__ == "__main__":
    out, part, parts, m, which = A[0], int(A[1]), int(A[2]), int(A[3]), A[4]
    R = []
    only = [int(a) for a in A[5].split(",")] if len(A) > 5 else range(g["COUNT"]["Q"])
    for i in list(only)[part::parts]:
        X, y, name, _ = g["data"]("Q", i)
        use = g["_keep"]["Q"][0].use
        t = time.time()
        for case in ("original", "added"):
            V = X if case == "original" else add(X, m, np.random.default_rng([61, i, m]))
            O, r = outputs(V, which == "fast")
            for o in y:
                v = y[o].to_numpy()
                c = o == "class"
                for (q, d), Y in O.items():
                    l, f = use(np.asarray(Y, float), v, c, q == "No reduction")
                    R.append(
                        dict(
                            i=i,
                            name=name,
                            outcome=o,
                            categorical=c,
                            n=len(X),
                            p=X.shape[1],
                            added=0 if case == "original" else m,
                            method=q,
                            d=d,
                            linear=l,
                            forest=f,
                            recovered=r.recovered,
                        )
                    )
        pd.DataFrame(R).to_csv(W + "/.cache/" + out, index=False)
        a = pd.DataFrame(R)
        a = a[a.i == i]
        a["s"] = (a.linear + a.forest) / 2
        print(
            i,
            name,
            X.shape,
            a[a.d.isin([0, 2])].groupby(["method", "added"]).s.mean().unstack().round(2).to_dict("index"),
            "%.0f s" % (time.time() - t),
            flush=True,
        )
