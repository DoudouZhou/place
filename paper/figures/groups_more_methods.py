"""Two-dimensional outputs of the five other methods for the seven public data sets, in the settings of the tables.   python groups_more_methods.py OUT.npz"""

import os, sys, types, time, warnings

warnings.filterwarnings("ignore")
W = os.environ["PLACE_DIR"]
os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
sys.path = [p for p in sys.path if p and os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
out = sys.argv[1]
sys.argv = sys.argv[:1]
import numba, umap, numpy as np
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist

src = open(W + "/real_data.py").read().split('if __name__ == "__main__":')[0]
g = dict(__name__="real_data", __file__=W + "/real_data.py")
exec(compile(src, W + "/real_data.py", "exec"), g)
E = g["E"]
E.umap = umap
O = {}
for i in sorted(range(len(g["NAMES"])), key=lambda i: g["data"]("U", i)[0].shape[0]):
    t = time.time()
    X, y, name, _ = g["data"]("U", i)
    X = X[:, X.std(0) > 1e-12]
    Z = E.z01(X)
    D1 = cdist(Z, Z, "cityblock")
    Q = E.mds(D1)
    O[name + "|y"] = y
    O[name + "|MDS"] = Q[:, :2]
    O[name + "|KSE"] = E.kse(Z, 0.5)[:, 1:3]
    O[name + "|t-SNE1"] = TSNE(
        2, perplexity=30, metric="precomputed", init=Q[:, :2] / Q[:, 0].std() * 1e-4, random_state=0
    ).fit_transform(D1)
    O[name + "|UMAP1"] = umap.UMAP(random_state=0, n_neighbors=15, metric="manhattan", n_jobs=1).fit_transform(Z)
    O[name + "|Meta"] = E.meta(Z)
    np.savez_compressed(out, **O)
    print(
        name,
        X.shape,
        {
            m: round(E.judge(Y=np.asarray(O[f"{name}|{m}"], float), g=y)["same"], 3)
            for m in ("MDS", "t-SNE1", "UMAP1", "KSE", "Meta")
        },
        "%.0f s" % (time.time() - t),
        flush=True,
    )
