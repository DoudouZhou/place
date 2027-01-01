"""Results of PLACE with the suggested number of dimensions and with all axes for the studies in which only one of them was kept.   python -I suggested_dimensions.py WHAT PART PARTS OUT.csv
stab   stability on the 26 data sets of Section 5.1 (as stability_real.py: as many variables as the data set has, and 100 variables)          sd   latent positions that affect only the standard deviations (as standard_deviations.py)
more   eight groups, independent noise, paths and squares, a group in the center, copies with errors (tasks P, N, S, G, K of further_settings.py)
Kept: one row for each data set and method."""

import os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
what, part, parts, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
NET = W + "/.cache/got/place.npz"
t0 = time.time()
R = []
import numba, umap, numpy as np, pandas as pd
from scipy.spatial.distance import cdist


def three(r, n):
    """coordinates on all axes and with the suggested number of dimensions"""
    F = np.asarray(r.position(n), float)
    return {"all axes": F[:, np.abs(F).max(0) > 1e-9], "suggested number": np.asarray(r.position(r.d), float)}


def save(j, J):
    pd.DataFrame(R).to_csv(W + "/.cache/" + out, index=False)
    print(j + 1, "of", J, "%.0f s" % (time.time() - t0), flush=True)


if what == "stab":
    sys.argv = ["real_computed.py"]
    src = (
        open(W + "/real_computed.py").read().split('\nif __name__ == "__main__":')[0].replace("A = sys.argv[1:]\n", "")
    )
    exec(compile(src, W + "/real_computed.py", "exec"))

    def near(Y, k=10):
        D = cdist(Y, Y)
        np.fill_diagonal(D, np.inf)
        return np.argpartition(D, k, 1)[:, :k]

    J = [i for i in range(g["COUNT"]["Q"])][part::parts]
    for j, i in enumerate(J):
        X, y, name, _ = g["data"]("Q", i)
        n, p = X.shape
        f = lambda Q: g["fit"](Q[:, Q.std(0) > 1e-12], NET)
        r0 = f(X)
        O = {k: near(v) for k, v in three(r0, n).items()}
        for M, m in (("p", p), ("100", 100)):
            r1 = f(add(X, m, np.random.default_rng([61, i, m])))
            V = {k: near(v) for k, v in three(r1, n).items()}
            for k in O:
                R.append(
                    dict(
                        i=i,
                        name=name,
                        n=n,
                        p=p,
                        M=M,
                        added=m,
                        method=k,
                        kept=float(np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(O[k], V[k])])),
                        d=r0.d,
                        d_added=r1.d,
                        recovered=r0.recovered,
                        recovered_added=r1.recovered,
                    )
                )
        save(j, len(J))
else:
    import importlib.util as iu, types

    def load(name, f):
        s = iu.spec_from_file_location(name, f)
        m = iu.module_from_spec(s)
        sys.modules[name] = m
        s.loader.exec_module(m)
        return m

    L = load("place_", W + "/place/place.py")
    sys.path.insert(0, W)
    sys.argv = ["x"]
    if what == "sd":
        s = open(W + "/standard_deviations.py").read().split('if __name__ == "__main__":')[0]
        S = types.ModuleType("standard_deviations")
        S.__file__ = W + "/standard_deviations.py"
        exec(compile(s, W + "/standard_deviations.py", "exec"), S.__dict__)
        E = S.E
        J = [(q, p, b) for b in range(20) for p in (100, 500) for q in (1, 2, 4)][part::parts]
        for j, (q, p, b) in enumerate(J):
            X, G = S.data(q, p, b)
            T = E.true(G)
            r = L.fit(X, NET)
            R += [dict(q=q, p=p, rep=b, method=k, d=r.d, **E.judge(Y=Y, **T)) for k, Y in three(r, len(X)).items()]
            if j % 10 == 9 or j == len(J) - 1:
                save(j, len(J))
    else:
        M = load("further_settings", W + "/further_settings.py")
        M.X_.umap = umap
        J = [k for t in "PN" for k in M.keys(t)][part::parts]
        for j, k in enumerate(J):
            Q, c = M.make(k)
            F = [three(L.fit(X[:, X.std(0) > 1e-12], NET), len(X)) for X in Q]
            for m in F[0]:
                Y = [f[m] for f in F]
                if m == "all axes" and len(Y) > 1:
                    u = min(y.shape[1] for y in Y)
                    Y = [y[:, :u] for y in Y]
                if k[0] == "N" and Y[0].shape[1] < 2:
                    Y = [np.c_[y, np.zeros(len(y))] for y in Y]
                R.append(dict(task=k[0], key=str(k[1:-1]), rep=k[-1], method=m, d=Y[0].shape[1], **M.judge(k[0], Y, c)))
            if j % 10 == 9 or j == len(J) - 1:
                save(j, len(J))
print("DONE")
