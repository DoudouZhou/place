"""t-SNE and UMAP with the Euclidean distance on all standardized variables instead of the first 50 principal components.   python -I all_variables.py PART PARTS OUT.csv
The same data sets, tuning parameters, and measures as in mechanisms.py: 18 mechanisms with 100 and 500 variables (20 data sets each) and two groups that differ in the variances (six strengths, 20 data sets each).
Kept: one row for each method and data set."""

import os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
part, parts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
import numba, umap, numpy as np, pandas as pd, importlib.util as iu
from sklearn.manifold import TSNE

sys.path.insert(0, W)
sys.argv = ["mechanisms.py"]
s = iu.spec_from_file_location("mechanisms_", W + "/mechanisms.py")
E = iu.module_from_spec(s)
sys.modules["mechanisms_"] = E
s.loader.exec_module(E)
E.umap = umap
K = E.keys_("M") + [k for k in E.keys_("F") if k[1][0] == 1 and k[3] < 20]
K = K[part::parts]
R = []
t0 = time.time()
for j, k in enumerate(K):
    X, G, g, name, value = E.make(k)
    X = X[:, X.std(0) > 1e-12]
    Z = E.z01(X)
    T = E.true(G)
    C = E.pcs(Z)[0]
    for m, Y in (
        ("t-SNE", TSNE(2, perplexity=30, init=C[:, :2] / C[:, 0].std() * 1e-4, random_state=0).fit_transform(Z)),
        ("UMAP", umap.UMAP(random_state=0, n_neighbors=15, n_jobs=1).fit_transform(Z)),
    ):
        R.append(
            dict(
                task=k[0],
                name=name,
                value=value,
                p=k[2],
                rep=k[3],
                method=m,
                setting="all variables",
                kept=float((C[:, :50] ** 2).sum() / (C**2).sum()),
                **E.judge(g=g, Y=Y.astype(float), **T)
            )
        )
    if j % 20 == 19 or j == len(K) - 1:
        pd.DataFrame(R).to_csv(W + "/.cache/" + out, index=False)
        print(j + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
