"""Numbers of the table that compares methods applied to the first 50 principal components and to all variables.   python -I table_input.py      writes results/pre.tex
reads .cache/allvars_[01].csv (18 mechanisms, all variables; the results for the principal components are those of the main tables), .cache/realall_U.csv and realall_R.csv (real data, both versions computed with the same initial values), .cache/meta_visualization_input.csv (meta-visualization)
"""

import os, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}
IN = {"50 components": "pc", "all variables": "all"}
a = pd.concat([pd.read_csv(C + f"allvars_{i}.csv") for i in (0, 1)])
a = a[a.task == "M"]
assert (a.groupby(["name", "p", "method"]).size() == 20).all() and a.name.nunique() == 18
for (m, p), v in a.groupby(["method", "p"]).near.mean().items():
    O[f"pre.{m}.all.{p}"] = "%.3f" % v
u = pd.read_csv(C + "realall_U.csv")
r = pd.read_csv(C + "realall_R.csv")
assert u.name.nunique() == 7 and r.i.nunique() == 127
for (m, k), v in u.groupby(["method", "input"]).same.mean().items():
    O[f"pre.{m}.{IN[k]}.public"] = "%.2f" % v
for (m, k), v in r.groupby(["method", "input"]).auc.mean().items():
    O[f"pre.{m}.{IN[k]}.recordings"] = "%.2f" % v
t = u[u.method == "t-SNE"].pivot_table(index="name", columns="input", values="same")
print(t.round(4).to_string())
for k in IN:
    O[f"pre.books.{IN[k]}"] = "%.2f" % t.loc["texts", k]
    O[f"pre.others.{IN[k]}"] = "%.2f" % t.drop(index="texts")[k].mean()
b = pd.read_csv(C + "meta_visualization_input.csv")
assert b[b.task == "M"].groupby(["name", "p", "method"]).size().eq(4).all() and b[b.task == "U"].name.nunique() == 5
for (p, k), v in b[b.task == "M"].groupby(["p", "method"]).v.mean().items():
    O[f"pre.meta.{IN[k]}.{p}"] = "%.3f" % v
for k, v in b[b.task == "U"].groupby("method").v.mean().items():
    O[f"pre.meta.{IN[k]}.public"] = "%.2f" % v
O = {k.replace("t-SNE", "tsne").replace("UMAP", "umap"): v for k, v in O.items()}
open(W + "/results/pre.tex", "w").write(
    "% written by table_input.py; do not edit by hand\n" + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items()) + "\n"
)
print(open(W + "/results/pre.tex").read())
