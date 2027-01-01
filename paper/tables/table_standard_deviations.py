"""Table on positions that affect only the standard deviations.   python -I table_standard_deviations.py RIVALS.csv PLACE.csv      writes results/sd.tex"""

import sys, os, pandas as pd

W = os.environ["PLACE_DIR"]
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:3]])
u = pd.concat(
    [pd.read_csv(f) for f in sys.argv[3:]]
)  # further files: suggested_dimensions.py sd, coordinates with the suggested number of dimensions
if len(u):
    k = ["p", "q", "rep"]
    o = d[d.method == "PLACE, coordinates"].set_index(k).near.sort_index()
    w = u[u.method == "all axes"].set_index(k).near.sort_index()
    print("all axes, largest difference between the two runs", (o - w).abs().max(), len(o), len(w))
    d = pd.concat(
        [d[d.method != "PLACE, coordinates"], u[u.method == "suggested number"].assign(method="PLACE, coordinates")]
    )
C = [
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
m = d.pivot_table(index=["p", "q"], columns="method", values="near")[C]
s = d.pivot_table(index=["p", "q"], columns="method", values="near", aggfunc="sem")[C]
print(m.round(3).to_string())
print("largest standard error", s.max().max())
print(d[d.method == "PLACE, coordinates"].groupby(["p", "q"])[["recovered", "true"]].mean().round(3).to_string())
L = []
for i, ((p, q), r) in enumerate(m.iterrows()):
    b = r.round(2).max()
    L.append(
        (str(p) if i % 3 == 0 else "")
        + f" & {q} & "
        + " & ".join(
            (
                ""
                if b - round(v, 2) < 0.095
                else "\\cellcolor{%s}"
                % ("gray!12" if b - round(v, 2) < 0.195 else "gray!26" if b - round(v, 2) < 0.295 else "red!25")
            )
            + ("\\textbf{%.2f}" if round(v, 2) == b else "%.2f") % v
            for v in r
        )
        + "\\\\"
    )
se = -(-s.max().max() * 100 // 1) / 100
n = d.rep.nunique()
print("data sets", n)
open(W + "/results/sd.tex", "w").write(
    "% written by table_standard_deviations.py; do not edit by hand\n\\defres{sd.rows}{"
    + "\n".join(L)
    + "}\n\\defres{sd.se}{%.2f}\n" % se
)
