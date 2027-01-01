"""Table on the books with rare words removed.   python table_books.py      reads .cache/books.csv, .cache/real_data/ (all words), writes results/books.tex"""

import os, glob, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
d = pd.read_csv(C + "books.csv")
t = d.pivot(index="at_least", columns="method", values="same")
t["PLACE, coordinates"] = t["PLACE, suggested number"]
w = d.groupby("at_least").words.first()
COL = [
    "PCA",
    "PLACE, coordinates",
    "MDS, Manhattan",
    "t-SNE",
    "t-SNE, Manhattan",
    "UMAP",
    "UMAP, Manhattan",
    "KSE",
    "Meta",
    "PLACE, visualization",
]
a = pd.concat([pd.read_csv(f) for f in glob.glob(C + "real_data/rivals_U_*.csv")])
a = a[(a.name == "texts") & (a.default == True)].set_index("method").same
b = pd.concat([pd.read_csv(f) for f in glob.glob(C + "real_data/place_fin_U_*.csv")])
b = b[b.name == "texts"].set_index("method").same
t.loc[1] = pd.Series(
    {
        "PCA": a["PCA"],
        "PLACE, coordinates": b["suggested number"],
        "MDS, Manhattan": a["MDS, Manhattan"],
        "t-SNE": a["t-SNE"],
        "t-SNE, Manhattan": a["t-SNE, Manhattan"],
        "UMAP": a["UMAP"],
        "UMAP, Manhattan": a["UMAP, Manhattan"],
        "KSE": a["Kernel-spectral embedding"],
        "Meta": a["Meta-visualization"],
        "PLACE, visualization": b["visualization"],
    }
)
w[1] = 8266


def show(a):
    a = [round(float(x), 2) for x in a]
    b = max(a)
    return [
        (
            ""
            if b - x < 0.095
            else "\\cellcolor{%s}" % ("gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25")
        )
        for x in a
    ], ["\\textbf{%.2f}" % x if x == b else "%.2f" % x for x in a]


L = []
for k in sorted(t.index):
    g, v = show(t.loc[k, COL])
    L.append(f"{k} & {w[k]} & " + " & ".join(x + y for x, y in zip(g, v)) + "\\\\")
print(t[COL].round(3).to_string())
best = t[COL].idxmax(axis=1)
print(best.to_string())
open(W + "/results/books.tex", "w").write(
    "% written by table_books.py; do not edit by hand\n\\defres{books.rows}{" + "\n".join(L) + "}\n"
)
