"""Numbers and table on the stability of the results when computed variables are added to real data.   python table_stability.py      reads .cache/stable_p.csv and, if it exists, .cache/stable_100.csv; writes results/stab.tex"""

import os, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}
DROP = ["mental tests, school (class)"]  # the data set with two outcomes is used once
COL = [
    "PCA",
    "PLACE, coordinates",
    "MDS",
    "t-SNE",
    "t-SNE, Manhattan",
    "UMAP",
    "UMAP, Manhattan",
    "KSE",
    "Meta",
    "PLACE, visualization",
]
KEY = dict(zip(("pca", "place", "mds", "tsne", "tsne1", "umap", "umap1", "kse", "meta", "placev"), COL))
T = {}


def shade(x, b):
    return (
        ""
        if b - x < 0.095
        else "\\cellcolor{%s}" % ("gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25")
    )


for k, f in (("p", "stable_p.csv"), ("h", "stable_100.csv")):
    if not os.path.exists(C + f):
        continue
    d = pd.read_csv(C + f)
    q = pd.concat([pd.read_csv(C + f"suggest_stab_{i}.csv") for i in (0, 1)])
    q = q[q.M.astype(str) == ("p" if k == "p" else "100")]
    o = d[d.method == "PLACE, coordinates"].set_index("name").kept
    v = q[q.method == "all axes"].set_index("name").kept
    print("all axes, largest difference between the two runs", (o - v).abs().max())
    d = pd.concat(
        [d[d.method != "PLACE, coordinates"], q[q.method == "suggested number"].assign(method="PLACE, coordinates")]
    )
    d.to_csv(C + f.replace(".csv", "_chosen.csv"), index=False)
    d = d[~d.name.isin(DROP)]
    t = d.pivot_table(index="name", columns="method", values="kept")[COL]
    T[k] = t
    m = t.mean()
    two = [c for c in COL if c not in ("PCA", "PLACE, coordinates", "PLACE, visualization")]
    for a, c in KEY.items():
        O[f"stab.{k}.{a}"] = "%.2f" % m[c]
    O[f"stab.{k}.best2"] = "%.2f" % m[two].max()
    O[f"stab.{k}.other"] = "%.2f" % m[two + ["PCA"]].max()
    O[f"stab.{k}.n"] = str(len(t))
    O[f"stab.{k}.wins"] = str(int((t["PLACE, coordinates"] > t[two + ["PCA"]].max(axis=1)).sum()))
    O[f"stab.{k}.winsv"] = str(int((t["PLACE, visualization"] > t[two].max(axis=1)).sum()))
    print(
        k,
        len(t),
        m.round(3).to_dict(),
        {a: O[a] for a in O if a.startswith(f"stab.{k}.") and a.split(".")[-1] in ("best2", "other", "wins", "winsv")},
    )
    print(
        "smallest lead of the coordinates %.3f, of the visualization %.3f, of the visualization over PCA %.3f"
        % (
            (t["PLACE, coordinates"] - t[two + ["PCA"]].max(axis=1)).min(),
            (t["PLACE, visualization"] - t[two].max(axis=1)).min(),
            (t["PLACE, visualization"] - t["PCA"]).min(),
        )
    )
    q = d.drop_duplicates("name").set_index("name")
t = T["p"]
u = T.get("h")
info = pd.read_csv(C + "stable_p.csv").drop_duplicates("name").set_index("name")


def row(n, a, b, lead):
    x = [round(float(a[c]), 2) for c in COL]
    m = max(x)
    y = None if b is None else [round(float(b[c]), 2) for c in COL]
    return (
        lead
        + " & "
        + " & ".join(
            shade(v, m) + ("\\textbf{%.2f}" if v == m else "%.2f") % v + ("" if y is None else " (%.2f)" % y[i])
            for i, v in enumerate(x)
        )
        + "\\\\"
    )


L = [
    row(
        n,
        t.loc[n],
        u.loc[n] if u is not None and n in u.index else None,
        "%s & %d & %d"
        % (n.replace(" (class)", "").replace("mental tests, age", "mental tests"), info.loc[n, "n"], info.loc[n, "p"]),
    )
    for n in sorted(t.index)
]
O["stab.rows"] = "\n".join(L) + "\n\\midrule\n" + row("", t.mean(), u.mean() if u is not None else None, "Average & &")
open(W + "/results/stab.tex", "w").write(
    "% written by table_stability.py; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    + "\n"
)
