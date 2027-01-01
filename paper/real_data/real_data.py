"""Analysis of the real data in Section 5.  Every data set is one job; its results are kept in .cache/real_data/, and finished jobs are not repeated.

    python real_data.py rivals WORKERS KINDS                 competing methods (KINDS, joined by commas: P first group, Q second group, R recordings, U published collections)
    python real_data.py place WORKERS KINDS NET.npz TAG      PLACE with the released program

P, Q  outcomes that were removed from the data are predicted from 2, 5, and 10 coordinates by a linear model and by a random forest, five-fold cross-validation, five times with the same folds for all methods
R     two groups of recordings, U  data sets that were used to evaluate t-SNE, UMAP, and related methods:  groups among the ten nearest neighbors, by the functions of mechanisms.py
"""

import os, sys, time, types, warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
warnings.filterwarnings("ignore")
W = os.environ.setdefault("PLACE_DIR", os.path.dirname(os.path.abspath(__file__)))
C = W + "/.cache/"
OUT = C + "real_data/"
os.makedirs(OUT, exist_ok=True)
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import umap, numpy as np, pandas as pd, importlib.util as iu
from scipy.spatial.distance import cdist

MODE, WORKERS, KINDS = (sys.argv[1:4] + ["", "", ""])[:3] if len(sys.argv) > 3 else ("", "1", "")


def module(name, path, a=None, b=None, cut=None):
    s = open(path).read()
    s = s[s.index(cut[0]) : s.index(cut[1])] if cut else s
    if a is not None:
        assert a in s
        s = s.replace(a, b)
    m = types.ModuleType(name)
    m.__file__ = path
    sys.modules[name] = m
    exec(compile(s, path, "exec"), m.__dict__)
    return m


E = module("mechanisms", W + "/mechanisms.py", 'MODE = sys.argv[1] if len(sys.argv) > 1 else ""', 'MODE = ""')
E.umap = umap
COUNT = dict(P=15, Q=27, R=127, U=7)
NAMES = ["cell cycle", "time course", "ORL", "texts", "COIL20", "digits", "fashion"]
_keep = {}


def data(kind, i):
    """matrix of the recorded values, outcomes or groups, name, source"""
    if kind in "PQ":
        if kind not in _keep:
            m = module(
                "down_" + kind, C + dict(P="outcomes_development.py", Q="outcomes.py")[kind], "A = sys.argv[1:]", "A = []"
            )
            _keep[kind] = m, list(m.tables())
        m, L = _keep[kind]
        name, X, Y = L[i]
        X = X.drop(columns=["rlxall"]) if name == "sleep" else X
        X, Y = m.clean(X, Y)
        return X, Y, name, kind
    if kind == "R":
        if "R" not in _keep:
            _keep["R"] = module("recordings", C + "recordings.py").load()
        s, n, A, B = _keep["R"][i]
        X = np.vstack([A, B]).astype(float)
        return X[:, X.std(0) > 1e-12], np.repeat([0, 1], [len(A), len(B)]), n, s
    if "U" not in _keep:
        s = open(C + "known_groups.py").read()
        m = types.ModuleType("pub")
        m.__dict__.update(
            np=np,
            pd=pd,
            pickle=__import__("pickle"),
            gzip=__import__("gzip"),
            W=W,
            loadmat=__import__("scipy.io").io.loadmat,
            M=C + "pub/meta-visualization/Data/",
            SK=C + "real/scikit-feature/skfeature/data/",
        )
        exec(s[s.index("def load(n):") : s.index("for n in NAMES:")], m.__dict__)
        _keep["U"] = m
    X, y, _ = _keep["U"].load(NAMES[i])
    X = np.asarray(X, float)
    return X[:, X.std(0) > 1e-9], np.unique(np.asarray(y), return_inverse=True)[1], NAMES[i], "U"


def outputs(X):
    """d = 2, 5, 10 coordinates of every competing method; the default settings of scikit-learn and umap-learn"""
    from sklearn.manifold import TSNE

    Z = E.z01(X)
    R = {}
    Q = E.mds(cdist(Z, Z, "cityblock"))
    D1 = cdist(Z, Z, "cityblock")
    n = len(X)
    per = min(30, (n - 1) / 3)
    K = E.kse(Z, 0.5)
    for d in (2, 5, 10):
        t = (
            lambda M, **k: TSNE(d, perplexity=per, random_state=0, method="barnes_hut" if d < 4 else "exact", **k)
            .fit_transform(M)
            .astype(float)
        )
        for v, M in (("standardized", Z), ("original", X)):
            c = E.pcs(M)[0][:, :50]
            R["PCA", v, d] = c[:, :d]
            R["t-SNE", v, d] = t(c, init="pca")
            R["UMAP", v, d] = umap.UMAP(n_components=d, random_state=0, n_jobs=1).fit_transform(c).astype(float)
        R["MDS, Manhattan", "standardized", d] = Q[:, :d]
        R["t-SNE, Manhattan", "standardized", d] = t(D1, metric="precomputed", init=Q[:, :d] / Q[:, 0].std() * 1e-4)
        R["UMAP, Manhattan", "standardized", d] = (
            umap.UMAP(n_components=d, metric="manhattan", random_state=0, n_jobs=1).fit_transform(Z).astype(float)
        )
        R["Kernel-spectral embedding", "standardized", d] = K[:, 1 : d + 1]
    return R


def job(a):
    kind, i, net, tag = a
    f = OUT + (f"place_{tag}" if net else "rivals") + f"_{kind}_{i}.csv"
    if os.path.exists(f):
        return f, 0.0
    t = time.time()
    X, y, name, src = data(kind, i)
    n, p = X.shape
    base = dict(kind=kind, i=i, source=src, name=name, n=n, p=p)
    R = []
    if net:
        r = fit(X, net)
        base.update(recovered=r.recovered, d_suggested=r.d)
        if kind == "U":
            np.savez_compressed(
                OUT + f"maps_{tag}_{i}.npz",
                **{
                    name + "|y": y,
                    name + "|PLACE": r.map(),
                    name + "|PLACE, coordinates": r.position(2),
                    name + "|recovered": r.recovered,
                },
            )  # for the figure
    if kind in "PQ":
        use = _keep[kind][0].use
        O = {("PLACE", "", d): r.position(d) for d in (2, 5, 10)} if net else outputs(X)
        if net:
            O["PLACE", "suggested number", r.d] = r.position(r.d)
        else:
            O["No reduction", "", 0] = E.z01(X)
        for o in y:
            v = y[o].to_numpy()
            c = o == "class"
            for (m, s, d), Y in O.items():
                l, g = use(np.asarray(Y, float), v, c, m == "No reduction")
                R.append(dict(base, outcome=o, method=m, setting=s, d=d, linear=l, forest=g))
    elif net:
        for m, Y in (
            ("coordinates", r.position(len(r._Y))),
            ("suggested number", r.position(r.d)),
            ("two coordinates", r.position(2)),
            ("visualization", r.map()),
        ):
            R.append(dict(base, method=m, **E.judge(Y=np.asarray(Y, float)[:, np.abs(Y).max(0) > 1e-9], g=y)))
    else:
        E.make = lambda k: (X, None, y, name, 0.0)
        R = [
            dict(base, **{k: v for k, v in q.items() if k not in ("task", "name", "value", "p", "rep")})
            for q in E.rivals(("R", i, p, 0))
        ]
    pd.DataFrame(R).assign(seconds_all=time.time() - t).to_csv(f, index=False)
    return f, time.time() - t


def fit(X, net):
    if "place" not in _keep:
        sys.path.append(W + "/place")
        import place

        _keep["place"] = place
    return _keep["place"].fit(X, path=net)


if __name__ == "__main__":
    import multiprocessing as mp

    net, tag = (sys.argv[4], sys.argv[5]) if MODE == "place" else (None, None)
    J = [(k, i, net, tag) for k in KINDS.split(",") for i in range(COUNT[k])]
    with mp.get_context("spawn").Pool(int(WORKERS)) as pool:
        for f, s in pool.imap_unordered(job, J):
            print(os.path.basename(f), "%.0f s" % s, flush=True)
    print("DONE", flush=True)
