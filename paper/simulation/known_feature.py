"""PCA of a function of each variable that is chosen for the feature that differs (Section 4.3 and Supplement E.5).

    python -I known_feature.py OUT.csv

The data sets are those of the last three mechanisms of Table 2 (single_features.py). Two components are used, which is the number of factors."""

import os, sys

OUT, sys.argv = sys.argv[1], sys.argv[:1]
import umap, numpy as np, pandas as pd  # umap is imported before this folder is searched
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import single_features as S

E = S.E


def tail(x, t=0.8):
    """derivative of the log density of the mixture of N(0, 1 - t) and N(0, 1 + t) with respect to t"""
    a, b = norm.pdf(x, scale=np.sqrt(1 - t)), norm.pdf(x, scale=np.sqrt(1 + t))
    da = 1 / (2 * (1 - t)) - x**2 / (2 * (1 - t) ** 2)
    db = -1 / (2 * (1 + t)) + x**2 / (2 * (1 + t) ** 2)
    return (a * da + b * db) / (a + b)


FUNCTIONS = {"variance": np.abs, "skewness": lambda x: np.clip(x, -3, 3) ** 3 - 3 * x, "tails": tail}

if __name__ == "__main__":
    R = []
    for p in (100, 500):
        for kind in S.KINDS:
            for b in range(20):
                X, G, _ = S.data(kind, b, 200, p)
                T = E.true(G)
                for feature, f in FUNCTIONS.items():
                    Y = f((X - X.mean(0)) / X.std(0))
                    Y = Y - Y.mean(0)
                    U, l, _ = np.linalg.svd(Y / Y.std(0), full_matrices=False)
                    near = E.judge(Y=U[:, :2] * l[:2], g=None, **T)["near"]
                    R.append(dict(p=p, mechanism=kind, rep=b, function=feature, near=near))
    d = pd.DataFrame(R)
    d.to_csv(OUT, index=False)
    print(d.pivot_table(index=["p", "mechanism"], columns="function", values="near", sort=False).round(3).to_string())
