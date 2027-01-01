"""Two-dimensional outputs for the published collections, for the figure in the supplement.   python groups_methods.py OUT.npz [NET.npz]      (with a network: only PLACE)"""

import os, sys

W = os.environ["PLACE_DIR"]
sys.argv, A = sys.argv[:1], sys.argv[1:]
src = open(W + "/real_data.py").read().split('if __name__ == "__main__":')[0]
g = dict(__name__="real_data", __file__=W + "/real_data.py")
exec(compile(src, W + "/real_data.py", "exec"), g)
import numpy as np, umap
from sklearn.manifold import TSNE
from scipy.spatial.distance import cdist

O = {}
for i, n in enumerate(g["NAMES"]):
    X, y, name, _ = g["data"]("U", i)
    O[name + "|y"] = y
    if len(A) > 1:
        r = g["fit"](X, A[1])
        O[name + "|PLACE"] = r.map()
        O[name + "|PLACE, coordinates"] = r.position(2)
        O[name + "|recovered"] = r.recovered
    else:
        Z = g["E"].z01(X)
        C = g["E"].pcs(Z)[0][:, :50]
        O[name + "|PCA"] = C[:, :2]
        O[name + "|t-SNE"] = TSNE(2, init="pca", random_state=0).fit_transform(C)
        O[name + "|UMAP"] = umap.UMAP(random_state=0, n_jobs=1).fit_transform(C)
    np.savez_compressed(A[0], **O)
    print(name, X.shape, flush=True)
