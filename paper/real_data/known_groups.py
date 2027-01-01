"""Reads the seven published collections of Section 5.2.  real_data.py loads the function load and gives it the names M, SK, and W of the folders."""

import numpy as np, pandas as pd, pickle, gzip
from scipy.io import loadmat

NAMES = []


def load(n):
    r = np.random.default_rng(0)
    if n == "digits":
        A = np.loadtxt(M + "minst/mnist_test.csv", delimiter=",", dtype=np.float32)
        k = r.permutation(len(A))[:2000]
        return A[k, 1:] / 255, A[k, 0].astype(int), False
    if n == "fashion":
        f = W + "/.cache/fresh3/fm/data/fashion/t10k-"
        X = np.frombuffer(gzip.open(f + "images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 784) / 255.0
        y = np.frombuffer(gzip.open(f + "labels-idx1-ubyte.gz").read(), np.uint8, offset=8)
        k = r.permutation(len(X))[:2000]
        return X[k], y[k].astype(int), False
    if n in ("COIL20", "ORL"):
        m = loadmat(SK + n + ".mat")
        X = np.asarray(m["X"], float)
        return X / X.max(), m["Y"].ravel().astype(int), False
    if n == "texts":
        A = pd.read_csv(M + "AllBooks_baseline_DTM_Labelled.csv")
        y = A.iloc[:, 0].astype(str).str.replace(r"_.*", "", regex=True).to_numpy()
        return A.iloc[:, 1:].to_numpy(float), y, True
    if n == "cell cycle":
        T = [
            pd.read_csv(M + f"E-MTAB-2805/{s}_singlecells_counts.txt", sep="\t", low_memory=False)
            for s in ("G1", "S", "G2M")
        ]
        k = ~T[0].iloc[:, 0].astype(str).str.startswith("ERCC")
        C = np.hstack([t.loc[k].iloc[:, 4:].to_numpy(float) for t in T]).T
        C = C[:, (C > 0).sum(0) >= 3]
        L = np.log1p(C / C.sum(1, keepdims=True) * 1e4)
        return L[:, np.argsort(-L.var(0))[:2000]], np.repeat(["G1", "S", "G2M"], 96), True
    if n == "cell cycle, genes chosen by stage":
        from scipy.stats import ttest_ind

        X, y, _ = load("cell cycle")
        p = np.array([ttest_ind(X[y == g], X[y != g], equal_var=False).pvalue for g in ("G1", "S", "G2M")]).min(0)
        o = np.argsort(p)
        b = p[o] * len(p) / np.arange(1, len(p) + 1)
        b = np.minimum.accumulate(b[::-1])[::-1]
        k = np.zeros(len(p), bool)
        k[o] = b < 0.3
        return X[:, k], y, True
    if n == "time course":
        return pickle.load(open(W + "/.cache/pub/timecourse.pkl", "rb")) + (True,)


for n in NAMES:
    load(n)
