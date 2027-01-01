"""Computing times of t-SNE and UMAP on one core.   python times.py"""

import os, sys, time, warnings

os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
import importlib.util, numpy as np

warnings.simplefilter("ignore")
import umap
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

r = np.random.default_rng(0)
umap.UMAP(random_state=0, n_jobs=1).fit_transform(r.normal(size=(100, 10)))  # compile first, not timed
for n, p in ((300, 100), (900, 100), (1000, 1000), (2000, 100), (5000, 100), (10000, 100)):
    X = r.normal(size=(n, p))
    x = (X - X.mean(0)) / X.std(0)
    c = time.process_time()
    y = PCA(50, random_state=0).fit_transform(x)
    TSNE(random_state=0, init="pca", n_jobs=1).fit_transform(y)
    a = time.process_time() - c
    c = time.process_time()
    y = PCA(50, random_state=0).fit_transform(x)
    umap.UMAP(random_state=0, n_jobs=1).fit_transform(y)
    b = time.process_time() - c
    print(n, p, "t-SNE %.1f s   UMAP %.1f s   (processor time, one core)" % (a, b), flush=True)
print("DONE")
