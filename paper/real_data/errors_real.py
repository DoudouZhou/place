"""Does the reported error of an observation agree with what can be checked on real data?   python -I errors_real.py groups|halves|halvesU [NUMBERS]
groups  the seven public data sets with known groups: reported error of every observation and proportion of its ten nearest neighbors that belong to its group
halves  the public data sets of Section 5.1 with at least 30 variables: the variables are divided at random into two halves, three times.  Reported error of every observation (average of the halves) and proportion of its ten nearest neighbors that are the same for both halves
        and squared distance between the two positions of the observation, computed from the symmetric square roots, which do not depend on the orientation of the axes
Kept: values per observation (errors, proportion, squared distance), numbered by data set."""

import os, sys, time

W = os.environ["PLACE_DIR"]
what = sys.argv[1]
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
sys.argv = sys.argv[:1]
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import numba, umap, numpy as np, pandas as pd
from scipy.spatial.distance import cdist

src = open(W + "/real_data.py").read().split('if __name__ == "__main__":')[0]
g = dict(__name__="real_data", __file__=W + "/real_data.py")
exec(compile(src, W + "/real_data.py", "exec"), g)
NET = W + "/.cache/got/place.npz"


def near(Y, k=10):
    D = cdist(Y, Y)
    np.fill_diagonal(D, np.inf)
    return np.argpartition(D, k, 1)[:, :k]


def coords(r, n):
    F = r.position(n)
    return F[:, np.abs(F).max(0) > 1e-9]


def root(Y):
    l = np.sqrt((Y**2).sum(0))
    return (
        Y / l
    ) @ Y.T  # (Y Y')^(1/2), because the columns of Y are orthogonal.  It does not depend on the orientation of the axes


R, t0 = {}, time.time()
KIND = "U" if what in ("groups", "halvesU") else "Q"
for i in (map(int, ONLY.split(",")) if ONLY else range(g["COUNT"][KIND])):
    X, y, name, _ = g["data"](KIND, i)
    X = np.asarray(X, float)
    X = X[:, X.std(0) > 1e-12]
    n, p = X.shape
    if what == "groups":
        c = (y.iloc[:, 0] if hasattr(y, "iloc") else pd.Series(np.asarray(y))).astype(str).to_numpy()
        r = g["fit"](X, NET)
        a = near(coords(r, n))
        v = (c[a] == c[:, None]).mean(1)
        R[name] = np.stack([r.error, v])
        print(
            name,
            X.shape,
            "purity %.3f" % v.mean(),
            "rank correlation %.2f" % pd.Series(r.error).corr(pd.Series(v), "spearman"),
            "%.0f s" % (time.time() - t0),
            flush=True,
        )
    else:
        if p < 30 or name.startswith("mental tests"):
            print("skipped", name, X.shape)
            continue
        for b in range(3 if KIND == "Q" else 1):
            j = np.random.default_rng([71, i, b]).permutation(p)
            r = [g["fit"](X[:, q][:, X[:, q].std(0) > 1e-12], NET) for q in (j[: p // 2], j[p // 2 :])]
            u, v = [near(coords(a, n)) for a in r]
            s = np.array([len(np.intersect1d(a, b_)) for a, b_ in zip(u, v)]) / 10
            e = (r[0].error + r[1].error) / 2
            S = [root(coords(a, n)) for a in r]
            m = ((S[0] - S[1]) ** 2).sum(1)
            R[f"{name}|{b}"] = np.stack([e, s, m, r[0].error, r[1].error])
            print(
                name,
                X.shape,
                b,
                "same neighbors %.3f" % s.mean(),
                "rank correlation %.2f" % pd.Series(e).corr(pd.Series(s), "spearman"),
                "| squared difference of the positions %.3f, reported errors %.3f + %.3f, rank correlation %.2f"
                % (m.mean(), r[0].error.mean(), r[1].error.mean(), pd.Series(e).corr(pd.Series(m), "spearman")),
                "%.0f s" % (time.time() - t0),
                flush=True,
            )
    np.savez_compressed(W + f"/.cache/obserr_{what}{ONLY.replace(',', '')}.npz", **R)
print("DONE")
