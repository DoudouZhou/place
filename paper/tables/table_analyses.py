"""Clustering, ordering, tests, and prediction (Table 3 and the numbers in Section 5.3).   python table_analyses.py
Reads the results of subsequent_analyses.py (analyses_*.csv) and .cache/prediction_46.csv, which table_data_sets.py writes, and writes results/analyses.tex."""

import os, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}
METHODS = ["No reduction", "PCA", "PLACE", "MDS", "t-SNE", "UMAP", "KSE", "PLACE, visualization"]
read = lambda f: pd.read_csv(C + f).replace({"method": {"MDS, Manhattan": "MDS"}})
mean = lambda d, c: d.groupby("method")[c].mean()

clusters = mean(read("analyses_clusters_U.csv"), "ari")
recordings = mean(read("analyses_clusters_R.csv"), "ari")
o = read("analyses_order.csv")
objects = mean(o[o.data == "COIL20"], "value")
cells = mean(o[o.data == "time course"], "value")
t = read("analyses_tests.csv")
t["reject"] = (t.pvalue <= 0.05).astype(float)
power, level = mean(t[t.null == 0], "reject"), mean(t[t.null == 1], "reject")
P = pd.read_csv(C + "prediction_46.csv", index_col=0)
k = P.pop("categorical").astype(bool)
continuous, categorical = P[~k].astype(float).mean(), P[k].astype(float).mean()
for s in (continuous, categorical):
    s["PLACE, visualization"] = np.nan  # only two dimensions


def head(x):
    return "\\multicolumn{9}{@{}l}{\\emph{%s}}\\\\" % x


def row(name, s):
    v = [None if np.isnan(s[m]) else round(float(s[m]), 2) for m in METHODS]
    b = max(x for x in v[1:] if x is not None)  # all variables are not compared
    c = ["--" if x is None else ("\\textbf{%.2f}" if x == b and i else "%.2f") % x for i, x in enumerate(v)]
    return name + " & " + " & ".join(c) + "\\\\"


gap = "\\addlinespace[3pt]"
O["ana.rows"] = "\n".join(
    [head("Clustering: adjusted Rand index"), row("Seven data sets", clusters), row("Recordings", recordings)]
    + [gap, head("Ordering: agreement with the known order"), row("Rotated objects", objects), row("Stem cells", cells)]
    + [gap, head("Testing: power at the level $0.05$"), row("Recordings", power)]
    + [gap, head("Prediction: variance explained or correct predictions")]
    + [row("Continuous outcomes", continuous), row("Categorical outcomes", categorical)]
)
for a, m in (("placev", "PLACE, visualization"), ("place", "PLACE"), ("tsne", "t-SNE"), ("umap", "UMAP"), ("pca", "PCA")):
    O["ari.pub." + a] = "%.2f" % clusters[m]
for a, m in (("place", "PLACE"), ("pca", "PCA"), ("full", "No reduction")):
    O["test." + a] = "%.2f" % power[m]
O["test.null"] = "%.2f" % (np.ceil(level.max() * 100 - 1e-9) / 100)
open(W + "/results/analyses.tex", "w").write("% written by table_analyses.py\n" + "".join("\\defres{%s}{%s}\n" % v for v in O.items()))
print({a: b for a, b in O.items() if a != "ana.rows"})
