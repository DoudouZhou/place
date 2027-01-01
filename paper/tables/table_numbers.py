"""Numbers in the text that the other programs do not write.   python table_numbers.py
Section 4.3: PCA of a function of each variable (known_feature.csv).  Section 5.2: classification data sets (classification_data_sets.csv) and recordings.
Supplement E.3: number of dimensions for 300 data sets (number_of_dimensions.csv), where d95 is the number of principal axes that contain 95% of the true position
and best is the number that the rule of PLACE gives for the true recovered proportions.  Writes results/numbers.tex."""

import os, re, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}

k = pd.read_csv(C + "known_feature.csv").pivot_table(index=["p", "mechanism"], columns="function", values="near")
for a, f in (("var", "variance"), ("skew", "skewness"), ("tails", "tails")):
    for p in (100, 500):
        O[f"inf.{a}.{p}"] = "%.2f" % k.loc[(p, f), f]
q = k.loc[100]
O["inf.other.max"] = "%.2f" % max(q.loc[m, f] for m in q.index for f in q.columns if m != f)

c = pd.read_csv(C + "classification_data_sets.csv")
m = c.groupby("method").same.mean()
O["common.n"] = str(c.name.nunique())
for a, b in (("placev", "PLACE, visualization"), ("tsne", "t-SNE"), ("umap", "UMAP")):
    O["common." + a] = "%.2f" % m[b]

d = pd.read_csv(C + "number_of_dimensions.csv")
factor = lambda c: np.exp(np.abs(np.log(d[c] / d.d95)).mean())
for a, b in (("curve", "place"), ("parallel", "parallel"), ("elbow", "elbow"), ("ratio", "ratio"), ("var80", "var80")):
    O["dim." + a] = "%.1f" % factor(b)
O["dim.agree"] = "$%.0f\\%%$" % (100 * (d.place == d.best).mean())
O["dim.close"] = "$%.0f\\%%$" % (100 * ((d.place - d.best).abs() <= 1).mean())

L = dict(re.findall(r"\\defres\{([^}]*)\}\{([^\n]*)\}\n", open(W + "/results/real_data.tex").read()))
OTHER = ("pca", "mds", "tsne", "tsne1", "umap", "umap1", "kse", "meta")
O["sigreal.all.other"] = "%.2f" % max(float(L["sigreal.all." + m]) for m in OTHER)
open(W + "/results/numbers.tex", "w").write("% written by table_numbers.py\n" + "".join("\\defres{%s}{%s}\n" % v for v in O.items()))
print(O)
