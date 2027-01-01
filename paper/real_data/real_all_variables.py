"""t-SNE and UMAP with the Euclidean distance on all standardized variables instead of the first 50 principal components, for the real data with more than 50 variables.   python -I real_all_variables.py KINDS PART PARTS OUT.csv
U: seven public collections, R: two groups of recordings; the proportion of the ten nearest neighbors from the same group and the AUC as in real_data.py.  Both versions are computed here with the same program, so only the first step differs.
"""

import os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
kinds, part, parts, out = sys.argv[1].split(","), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
sys.argv = ["real_data.py"]
import umap, numpy as np, pandas as pd, types
from sklearn.manifold import TSNE

g = types.ModuleType("real_data_")
g.__file__ = W + "/real_data.py"
sys.modules["real_data_"] = g
exec(compile(open(W + "/real_data.py").read(), g.__file__, "exec"), g.__dict__)
E = g.E
R = []
t0 = time.time()
J = [(k, i) for k in kinds for i in range(g.COUNT[k])][part::parts]
for j, (k, i) in enumerate(J):
    X, y, name, src = g.data(k, i)
    Z = E.z01(X)
    n, p = X.shape
    C = E.pcs(Z)[0]
    per = min(30, (n - 1) / 3)
    if p > 50:
        for v, M in (("50 components", C[:, :50]), ("all variables", Z)):
            for m, Y in (
                (
                    "t-SNE",
                    TSNE(2, perplexity=per, init=C[:, :2] / C[:, 0].std() * 1e-4, random_state=0).fit_transform(M),
                ),
                ("UMAP", umap.UMAP(random_state=0, n_neighbors=min(15, n - 1), n_jobs=1).fit_transform(M)),
            ):
                R.append(
                    dict(
                        kind=k,
                        i=i,
                        name=name,
                        source=src,
                        n=n,
                        p=p,
                        method=m,
                        input=v,
                        kept=float((C[:, :50] ** 2).sum() / (C**2).sum()),
                        **E.judge(Y=Y.astype(float), g=y)
                    )
                )
        pd.DataFrame(R).to_csv(W + "/.cache/" + out, index=False)
    print(j + 1, "of", len(J), name, n, p, "%.0f s" % (time.time() - t0), flush=True)
