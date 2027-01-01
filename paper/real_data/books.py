"""Chapters of religious books: all methods in their default settings when only words are kept that occur in at least a given number of chapters.   python books.py OUT.csv A [A ..]"""

import os, sys, time, types, warnings

warnings.filterwarnings("ignore")
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
W = os.environ["PLACE_DIR"]
C = W + "/.cache/"
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
os.chdir("/tmp")
import numba, umap, numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE

sys.path.insert(0, W + "/place")
import place

s = open(W + "/mechanisms.py").read()
E = types.ModuleType("mechanisms")
E.__file__ = W + "/mechanisms.py"
exec(
    compile(s.replace('MODE = sys.argv[1] if len(sys.argv) > 1 else ""', 'MODE = ""'), "mechanisms.py", "exec"),
    E.__dict__,
)
E.umap = umap
A = pd.read_csv(C + "pub/meta-visualization/Data/AllBooks_baseline_DTM_Labelled.csv")
y = np.unique(A.iloc[:, 0].astype(str).str.replace(r"_.*", "", regex=True).to_numpy(), return_inverse=True)[1]
X = A.iloc[:, 1:].to_numpy(float)
X = X[:, X.std(0) > 1e-9]
k = (X > 0).sum(0)
R = []


def put(a, p, m, Y):
    R.append(dict(at_least=a, words=p, method=m, same=E.judge(Y=np.asarray(Y, float), g=y)["same"]))
    print(a, p, m, round(R[-1]["same"], 3), flush=True)


for a in map(int, sys.argv[2:]):
    Q = X[:, k >= a]
    p = Q.shape[1]
    t = time.time()
    Z = E.z01(Q)
    P, sv = E.pcs(Z)
    pa = E.parallel(Q, sv, np.random.default_rng(1))
    D1 = cdist(Z, Z, "cityblock")
    M = E.mds(D1)
    put(a, p, "PCA", P[:, :pa])
    put(a, p, "MDS, Manhattan", M[:, :2])
    put(a, p, "t-SNE", TSNE(2, perplexity=30, init="pca", random_state=0).fit_transform(P[:, :50]))
    put(a, p, "UMAP", umap.UMAP(random_state=0, n_neighbors=15, n_jobs=1).fit_transform(P[:, :50]))
    put(
        a,
        p,
        "t-SNE, Manhattan",
        TSNE(
            2, perplexity=30, metric="precomputed", init=M[:, :2] / M[:, 0].std() * 1e-4, random_state=0
        ).fit_transform(D1),
    )
    put(
        a,
        p,
        "UMAP, Manhattan",
        umap.UMAP(random_state=0, n_neighbors=15, metric="manhattan", n_jobs=1).fit_transform(Z),
    )
    put(a, p, "KSE", E.kse(Z, 0.5)[:, 1:3])
    put(a, p, "Meta", E.meta(Z))
    r = place.fit(Q, C + "got/place.npz")
    F = r.position(len(Q))
    put(a, p, "PLACE, coordinates", F[:, np.abs(F).max(0) > 1e-9])
    put(a, p, "PLACE, visualization", r.map())
    put(a, p, "PLACE, suggested number", r.position(r.d))
    R.append(dict(at_least=a, words=p, method="recovered", same=r.recovered))
    print("   %.0f s" % (time.time() - t), flush=True)
    pd.DataFrame(R).to_csv(C + os.path.basename(sys.argv[1]), index=False)
