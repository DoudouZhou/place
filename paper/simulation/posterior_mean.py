"""Comparison of PLACE with the posterior mean (Figure S4).  For four types of data the posterior mean of the positions can be computed by a Markov chain when the type and its parameters are known.

    python posterior_mean.py OUT.csv P FIRST LAST       one line for each data set and method, P: number of variables, repetitions FIRST to LAST - 1

Types: two groups of 100 observations that differ in the mean, the variance, or the skewness (the data sets of task F in mechanisms.py), and a factor model with normal factors and loadings.
The paper uses the results of this program for PLACE, PCA, and the factor models (figure_s4/errors.csv).  The posterior means for two groups are from figure_s4.
Two chains are run for each data set.  The first starts at the true groups, which are a draw from the posterior, and the second at random groups; they must agree.
"""

import os, sys, time, types, warnings

warnings.filterwarnings("ignore")
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
W = os.environ["PLACE_DIR"]
C = W + "/.cache/"
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
os.chdir("/tmp")
import numba as nb, umap, numpy as np, pandas as pd
from scipy.stats import gamma

sys.path.insert(0, W + "/place")
import place

s = open(W + "/mechanisms.py").read()
E = types.ModuleType("mechanisms")
E.__file__ = W + "/mechanisms.py"
exec(
    compile(s.replace('MODE = sys.argv[1] if len(sys.argv) > 1 else ""', 'MODE = ""'), "mechanisms.py", "exec"),
    E.__dict__,
)


@nb.njit(fastmath=True)
def chain(A, z, sweeps, burn, seed):
    """swaps of one observation of each group; A[i, j] = log f_+(x_ij) - log f_-(x_ij); the signs of the variables are integrated out.  Returns the average of z z'"""
    np.random.seed(seed)
    n, p = A.shape
    S = np.zeros(p)
    G = np.zeros((n, n))
    acc = 0
    for i in range(n):
        for j in range(p):
            S[j] += 0.5 * z[i] * A[i, j]
    a = np.where(z > 0)[0]
    b = np.where(z < 0)[0]
    m = len(a)
    for t in range(sweeps):
        for _ in range(n):
            u, v = np.random.randint(m), np.random.randint(n - m)
            i, k = a[u], b[v]
            d = 0.0
            for j in range(p):  # log cosh of the new minus log cosh of the old sum
                x = abs(S[j])
                y = abs(S[j] - A[i, j] + A[k, j])
                d += y - x + np.log((1.0 + np.exp(-2.0 * y)) / (1.0 + np.exp(-2.0 * x)))
            if np.log(np.random.random()) < d:
                for j in range(p):
                    S[j] += A[k, j] - A[i, j]
                z[i], z[k] = -1.0, 1.0
                a[u], b[v] = k, i
                acc += 1
        if t >= burn:
            for i in range(n):
                for k in range(n):
                    G[i, k] += z[i] * z[k]
    return G / (sweeps - burn), acc / (sweeps * n)


def ratio(kind, X, strength):
    p = X.shape[1]
    k = np.sqrt(strength * 100 / p)
    if kind == "mean":
        return 0.33 * k * X
    if kind == "variance":
        h = np.tanh(k * np.arctanh(0.24))
        return -0.5 * np.log((1 + h) / (1 - h)) - 0.5 * X**2 * (1 / (1 + h) - 1 / (1 - h))
    a = 4 / (0.41 * k) ** 2
    q = np.sqrt(a)
    return np.clip(
        np.nan_to_num(gamma.logpdf(a + q * X, a), neginf=-60) - np.nan_to_num(gamma.logpdf(a - q * X, a), neginf=-60),
        -50,
        50,
    )


def factor(r, n, p, q, share):
    U = r.normal(size=(n, q))
    L = r.normal(size=(q, p)) * np.sqrt(share / q)
    return U @ L + np.sqrt(1 - share) * r.normal(size=(n, p)), U, L


def root(U, L, s2):
    """T for the positions in (2) of the factor model with noise variance s2"""
    U = U - U.mean(0)
    v = ((U @ L) ** 2).mean(0) + s2
    w, V = np.linalg.eigh((L / v) @ L.T)
    M = U @ (V * np.sqrt(np.maximum(w, 0)))
    M *= np.sqrt(len(U) / (M**2).sum())
    w, V = np.linalg.eigh(M.T @ M)
    B = M @ (V / np.maximum(w, 1e-300) ** 0.25)
    return B @ B.T


def gibbs(X, U, share, q, sweeps, burn, r):
    n, p = X.shape
    s2 = 1 - share
    t2 = share / q
    T = np.zeros((n, n))
    for t in range(sweeps):
        P = np.linalg.inv(U.T @ U / s2 + np.eye(q) / t2)
        L = P @ (U.T @ X) / s2 + np.linalg.cholesky(P) @ r.normal(size=(q, p))
        P = np.linalg.inv(L @ L.T / s2 + np.eye(q))
        U = (X @ L.T / s2) @ P + r.normal(size=(n, q)) @ np.linalg.cholesky(P).T
        if t >= burn:
            T += root(U, L, s2)
    return T / (sweeps - burn)


def full(Y):
    l = np.sqrt((Y**2).sum(0))
    k = l > 1e-9
    V = Y[:, k] / l[k]
    return (V * l[k]) @ V.T


def lines(base, T, S1, S2, X, g, seconds):
    n = len(T)
    S = (S1 + S2) / 2
    R = []
    r = place.fit(X, C + "got/place.npz")
    P = full(r.position(n))
    Z = E.z01(X[:, X.std(0) > 1e-12])
    Y, sv = E.pcs(Z)
    pa = E.parallel(X, sv, np.random.default_rng(1))
    Q = full(Y[:, :pa])
    Q = Q * (Q * T).sum() / (Q**2).sum()
    risk = lambda A: ((A - T) ** 2).sum() / n

    def auc(A):
        if g is None:
            return np.nan
        w, V = np.linalg.eigh(A)
        k = w > 1e-6 * w[-1]
        return E.judge(Y=V[:, k] * w[k], g=g).get("auc", np.nan)

    def score(A):
        """AUC of the leading eigenvector as a score for the group"""
        if g is None:
            return np.nan
        v = np.linalg.eigh(A - A.mean(0) - A.mean(1)[:, None] + A.mean())[1][:, -1]
        a = float(((v[g == 1][:, None] > v[g == 0]) + 0.5 * (v[g == 1][:, None] == v[g == 0])).mean())
        return max(a, 1 - a)

    common = dict(between=((S1 - S2) ** 2).sum() / n, seconds=seconds)
    R.append(
        dict(
            base,
            method="posterior",
            risk=risk(S),
            risk1=risk(S1),
            risk2=risk(S2),
            size=(S**2).sum() / n,
            excess=0.0,
            auc=auc(S),
            score=score(S),
            **common,
        )
    )
    R.append(
        dict(
            base,
            method="PLACE",
            risk=risk(P),
            size=r.recovered,
            excess=((P - S) ** 2).sum() / n,
            auc=auc(P),
            score=score(P),
            **common,
        )
    )
    R.append(
        dict(
            base,
            method="PCA",
            risk=risk(Q),
            size=np.nan,
            excess=((Q - S) ** 2).sum() / n,
            auc=auc(Q),
            score=score(Q),
            **common,
        )
    )
    return R


def job(key, sweeps=1200, burn=300):
    kind, i, p, b = key
    t = time.time()
    n = 200
    if kind == "factor":
        q, share = i
        r = np.random.default_rng([51, p, b, q, int(1000 * share)])
        X, U, L = factor(r, n, p, q, share)
        T = root(U, L, 1 - share)
        S1 = gibbs(X, U, share, q, 1500, 250, r)
        S2 = gibbs(X, r.normal(size=(n, q)), share, q, 1750, 500, r)
        g = None
        base = dict(type=f"factor {q}", strength=share, p=p, rep=b)
    else:
        X, g = E.feature(np.random.default_rng([35, E.FE.index(kind), i, p, b]), kind, n, p, E.ST[i])
        z = np.where(g == 0, 1.0, -1.0)
        T = np.outer(z, z) / np.sqrt(n)
        A = ratio(kind, X, E.ST[i]).astype(float)
        r = np.random.default_rng([52, i, p, b])
        S1 = chain(A, z.copy(), sweeps, 0, 1)[0] / np.sqrt(n)
        S2, acc = chain(A, r.permutation(z), sweeps + burn, burn, 2)
        S2 = S2 / np.sqrt(n)
        if ((S1 - S2) ** 2).sum() / n > 0.003:
            S1 = chain(A, z.copy(), 10 * sweeps, 0, 3)[0] / np.sqrt(n)
            S2 = chain(A, r.permutation(z), 11 * sweeps, sweeps, 4)[0] / np.sqrt(
                n
            )  # longer chains where the two do not agree
        base = dict(type=kind, strength=E.ST[i], p=p, rep=b, accepted=acc)
    return lines(base, T, S1, S2, X, g, time.time() - t)


if __name__ == "__main__":
    out, P_, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    E.umap = umap
    E.lib = lambda: None
    K = [(k, i, P_, b) for b in range(first, last) for k in ("mean", "variance", "skewness") for i in range(6)] + [
        ("factor", (q, a), P_, b) for b in range(first, last) for q in (1, 3) for a in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
    ]
    K = sorted(K, key=lambda k: k[3])
    R = []
    t0 = time.time()
    for c, k in enumerate(K):
        R += job(k)
        if c % 6 == 5 or c + 1 == len(K):
            pd.DataFrame(R).to_csv(C + out, index=False)
            print(c + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
