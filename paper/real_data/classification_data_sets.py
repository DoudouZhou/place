"""The 54 classification data sets of the Penn Machine Learning Benchmarks in Section 5.2.

    python -I classification_data_sets.py OUT.csv PART PARTS

Proportion of the ten nearest neighbors in the visualization that belong to the same class. The data sets are selected by their numbers of observations and variables:
at least 80 observations, at most 5000 variables, and at least four continuous variables, which are at least half of the variables. Simulated data and duplicates are excluded.
The files all_summary_stats.tsv (as summary.tsv) and NAME.tsv.gz of the benchmarks are read from PLACE_DIR/.cache/pmlb."""

import os, sys, warnings

warnings.filterwarnings("ignore")
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
sys.path.insert(0, W + "/place")
import umap, numpy as np, pandas as pd, place
from scipy.spatial.distance import cdist
from sklearn.manifold import TSNE

FOLDER = W + "/.cache/pmlb/"
EXCLUDED = (
    "_deprecated", "GAMETES", "Hill_Valley", "waveform", "ring", "twonorm", "led", "parity", "monk", "mux", "xd6",
    "threeOf9", "corral", "fourclass", "banana", "clean1_x", "simulated", "tokyo_x",
)  # fmt: skip


def names():
    s = pd.read_csv(FOLDER + "summary.tsv", sep="\t")
    k = (s.task == "classification") & (s.n_instances >= 80) & (s.n_features <= 5000)
    k &= (s.n_continuous_features >= 4) & (s.n_continuous_features >= s.n_features / 2)
    return list(s.dataset[k & ~s.dataset.str.startswith(EXCLUDED)].sort_values())


def same(Y, g, k=10):
    A = cdist(Y, Y)
    np.fill_diagonal(A, np.inf)
    return float((g[np.argsort(A, 1, kind="stable")[:, :k]] == g[:, None]).mean())


if __name__ == "__main__":
    out, part, parts = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    R = []
    for i, name in list(enumerate(names()))[part::parts]:
        d = pd.read_csv(FOLDER + name + ".tsv.gz", sep="\t", compression="gzip").dropna().drop_duplicates()
        if len(d) > 500:
            d = d.iloc[np.sort(np.random.default_rng([46, i]).permutation(len(d))[:500])]
        g = d.pop("target").to_numpy()
        X = d.to_numpy(float)
        X = X[:, X.std(0) > 1e-12]
        Z = (X - X.mean(0)) / X.std(0)
        O = {
            "PLACE, visualization": place.fit(X).visualization(),
            "t-SNE": TSNE(2, init="pca", random_state=0).fit_transform(Z),
            "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(Z),
        }
        for m, Y in O.items():
            R.append(dict(name=name, n=len(X), p=X.shape[1], method=m, same=same(np.asarray(Y, float), g)))
        pd.DataFrame(R).to_csv(out, index=False)
        print(i, name, X.shape, flush=True)
