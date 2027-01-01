"""The last three mechanisms of Table 2: two normal factors affect only the variances, only the skewness, or only the tails.

    python -I single_features.py place  OUT.csv WORKERS P          PLACE, P variables (100 or 500)
    python -I single_features.py rivals OUT.csv WORKERS P          the competing methods with all settings
    python -I single_features.py twelve OUT.csv WORKERS P          the twelve further methods

The measures and the methods are those of mechanisms.py and twelve_methods.py. Every line of OUT.csv is one data set and one method."""

import os, sys, time, types, warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
import umap, numpy as np, pandas as pd  # umap is imported before this folder is searched
from scipy.stats import gamma, norm

W = os.path.dirname(os.path.abspath(__file__))
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
sys.path.insert(0, W)
import mechanisms as E

E.umap = umap
KINDS = ["variance", "skewness", "tails"]
SKEW = np.linspace(-1.9, 1.9, 77)
TAIL = np.linspace(0, 0.98, 50)
U = (np.arange(400) + 0.5) / 400


def skewed_quantiles():
    """quantiles of the standardized gamma distributions with the skewness in SKEW"""
    Q = np.empty((len(SKEW), len(U)))
    for i, s in enumerate(SKEW):
        a = 4 / max(abs(s), 1e-3) ** 2
        q = (gamma.ppf(U if s >= 0 else 1 - U, a) - a) / np.sqrt(a) * (1 if s >= 0 else -1)
        Q[i] = norm.ppf(U) if abs(s) < 1e-2 else q
    return Q


def tailed_quantiles():
    """quantiles of the mixtures of N(0, 1 - a) and N(0, 1 + a) with a in TAIL"""
    x = np.linspace(-8, 8, 8001)
    F = lambda a: 0.5 * norm.cdf(x / np.sqrt(1 - a)) + 0.5 * norm.cdf(x / np.sqrt(1 + a))
    return np.array([np.interp(U, F(a), x) for a in TAIL])


def data(kind, b, n=200, p=100, q=2):
    """data set b, the matrix Z Z' of the latent positions, and the size of the signal relative to the detection limit"""
    r = np.random.default_rng([4647, KINDS.index(kind), p, b])
    a = E.z01(r.normal(size=(n, q)) @ r.normal(size=(q, p)))
    ratio = np.exp(r.uniform(np.log(4), np.log(16))) * (2 if kind == "skewness" else 1)
    rho = ratio * q * np.sqrt(p / n) / p
    if kind == "variance":
        S = np.exp(np.sqrt(rho / 2) * a)
        X = S * r.normal(size=(n, p))
        A = S / np.sqrt((S**2).mean(0))
        A = A - A.mean(0)
        G = A @ A.T
        return X, G * n / np.trace(G), ratio
    if kind == "skewness":
        t = np.clip(np.sqrt(6 * rho) * a, SKEW[0], SKEW[-1])
        t = np.where(np.abs(t) < 1e-3, 1e-3, t)
        k = 4 / t**2
        X = np.sign(t) * (r.gamma(k) - k) / np.sqrt(k)
        Q0, grid = skewed_quantiles(), SKEW
    else:
        t = 0.98 * norm.cdf(3 * a)
        X = r.normal(size=(n, p)) * np.sqrt(1 + t * r.choice([-1.0, 1.0], (n, p)))
        Q0, grid = tailed_quantiles(), TAIL
    f = (t - grid[0]) / (grid[1] - grid[0])  # linear interpolation between the quantile functions on the grid
    i = np.clip(f.astype(int), 0, len(grid) - 2)
    f = f - i
    G = np.zeros((n, n))
    for j in range(p):
        z = Q0[i[:, j]] * (1 - f[:, j, None]) + Q0[i[:, j] + 1] * f[:, j, None]
        z = z - z.mean(0)
        G += z @ z.T / z.shape[1]
    return X, G * n / np.trace(G), ratio


def make(k):
    X, G, _ = data(k[1], k[3], 200, k[2])
    return X, G, None, "Only the " + k[1], 0.0


E.make = make


def twelve(k):
    s = open(W + "/twelve_methods.py").read().split('if __name__ == "__main__":')[0]
    T = types.ModuleType("twelve")
    T.__file__ = W + "/twelve_methods.py"
    exec(compile(s, "twelve_methods.py", "exec"), T.__dict__)
    T.E = E
    R = []
    for q in ("", "graph", "local"):
        os.environ["SET"] = q
        R += T.run(k)
    return R


def one(a):
    mode, k = a
    return {"place": E.draw, "rivals": E.rivals, "twelve": twelve}[mode](k)


if __name__ == "__main__":
    import multiprocessing as mp

    mode, out, workers, p = ARGS[0], ARGS[1], int(ARGS[2]), int(ARGS[3])
    K = [(mode, ("V", kind, p, b)) for b in range(int(os.environ.get("REPS", 20))) for kind in KINDS]
    R = []
    t0 = time.time()
    with mp.get_context("spawn").Pool(workers) as pool:
        for i, q in enumerate(pool.imap_unordered(one, K)):
            R += q
            print(i + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
            pd.DataFrame(R).to_csv(out, index=False)
    print(pd.DataFrame(R).pivot_table(index="method", columns="name", values="near", sort=False).round(3).to_string())
