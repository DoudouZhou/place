"""Table of the further competing methods.   python table_twelve_methods.py
reads .cache/rmore_0.csv (PCA variants, SPASE), .cache/graph_0.csv and graphHC_0.csv (Isomap, LLE, densMAP, PHATE, PaCMAP), local_0.csv, local_1.csv, and localF_0.csv (LocalMAP), .cache/rmoreF_0.csv and graphF_0.csv (single features), and .cache/exam_*.csv (PLACE and the methods of the main tables on the same data sets); writes results/twelve_methods.tex
"""

import os, glob, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}
A = pd.concat(
    [
        pd.read_csv(C + f)
        for f in (
            "rmore_0.csv",
            "graph_0.csv",
            "graphHC_0.csv",
            "rmoreF4_0.csv",
            "graphF_0.csv",
            "local_0.csv",
            "local_1.csv",
            "localF_0.csv",
        )
        if os.path.exists(C + f)
    ],
    ignore_index=True,
)
ERR = ["Only the variance", "Only the skewness", "Only the tails"]
V_ = [f for f in (C + "single_features_twelve_100.csv", C + "single_features_twelve_500.csv") if os.path.exists(f)]
if V_:
    A = pd.concat([A] + [pd.read_csv(f).assign(task="M") for f in V_], ignore_index=True)
A = A.drop_duplicates(["task", "name", "value", "p", "rep", "method"])
print("failed:", A[A.get("error").notna()].groupby(["task", "method"]).size().to_dict() if "error" in A else 0)
COL = [
    "Isomap",
    "LLE",
    "densMAP",
    "PHATE",
    "PaCMAP",
    "LocalMAP",
    "PCA, squares",
    "PCA, variables and squares",
    "PCA, ranks",
    "Robust PCA",
    "Sparse PCA",
    "SPASE, Haar",
    "coordinates",
    "visualization",
]


def show(a):
    a = [round(float(x), 2) for x in a]
    b = max(a)
    return [
        (
            ""
            if b - x < 0.095
            else "\\cellcolor{%s}" % ("gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25")
        )
        + ("\\textbf{%.2f}" if x == b else "%.2f") % x
        for x in a
    ]


def wide(task, score, keys, exam):
    """one row for each data set that all methods have finished"""
    d = A[A.task == task].pivot_table(index=keys, columns="method", values=score).reset_index()
    e = pd.read_csv(C + exam)
    return (
        d.drop(columns=[c for c in ("PCA",) if c in d])
        .merge(e, on=keys)
        .dropna(subset=[c for c in COL if c in d.columns or c in e.columns])
    )


Z = lambda d: d.reindex(columns=COL)
m = wide("M", "near", ["name", "p", "rep"], "exam_M.csv")
print("data sets for each mechanism:", m.groupby(["p", "name"]).size().agg(["min", "max"]).to_dict())
g = m.groupby(["p", "name"]).mean(numeric_only=True)
MAIN = ["PCA", "MDS1", "tSNE", "tSNE1", "UMAP", "UMAP1", "KSE", "Meta"]
OUT = {
    "Rotating object",
    "Causal dependence among variables",
    "Heavy-tailed noise",
    "Products of factors",
    "Observation-specific scale",
}
ORDER = [
    l.split(" & ")[0]
    for l in open(W + "/results/results.tex")
    .read()
    .split("\\defres{mech100.rows}{")[1]
    .split("\n\\defres{")[0]
    .split("\n")
    if " & " in l and not l.startswith("Average")
]
line = lambda n: n + " & " + " & ".join(show(Z(g.loc[[(100, n)]]).iloc[0])) + "\\\\"
head = "\\multicolumn{15}{l}{\\emph{%s}}\\\\"
L = (
    [head % "Recovered neighbors, mechanisms covered by the training distribution"]
    + [line(n) for n in ORDER if n not in OUT and n not in ERR]
    + ["\\addlinespace[2pt]", head % "Recovered neighbors, mechanisms not covered by the training distribution"]
    + [line(n) for n in ORDER if n in OUT]
    + (["\\addlinespace[2pt]", head % "Recovered neighbors, factors that affect only one feature other than the mean"] + [line(n) for n in ORDER if n in ERR] if V_ else [])
)
a = Z(g).groupby("p").mean()
O["more.rows"] = (
    "\n".join(L)
    + "\n\\addlinespace[2pt]\n"
    + head % "Recovered neighbors, average over the $21$ mechanisms"
    + "\n$p=100$ & "
    + " & ".join(show(a.loc[100]))
    + "\\\\\n$p=500$ & "
    + " & ".join(show(a.loc[500]))
    + "\\\\"
)
x = g[[c for c in COL if c in g and c not in ("coordinates", "visualization")] + MAIN]
gap = x.max(axis=1) - g.coordinates
print(
    "largest shortfall of the coordinates from the best of all methods:\n",
    gap.sort_values(ascending=False).head(8).round(3).to_string(),
)
print("best other method there:", {k: x.loc[k].idxmax() for k in gap.sort_values(ascending=False).head(5).index})
short = (
    (g[[c for c in COL if c in g] + MAIN].max(axis=1).to_numpy()[:, None] - g[[c for c in COL if c in g] + MAIN])
    .groupby("p")
    .max()
    .T.round(2)
)
print("largest shortfall of every method:\n", short.to_string())
print(a.round(3).T.to_string())
print("averages of the methods in the main table:", g[MAIN].groupby("p").mean().round(3).to_dict())
O["more.short.place"] = "%.2f" % gap.loc[100].max()
O["more.short.place.500"] = "%.2f" % gap.loc[500].max()
v_ = A[(A.task == "M") & (A.method == "PCA, absolute values")].groupby(["p", "name"]).near.mean()
print("PCA of the absolute values, largest excess over PLACE:", (v_ - g.coordinates).max().round(3))
for p_ in (100, 500):
    O["more.abs.var.%d" % p_] = "%.2f" % v_[p_, "Only the variance"]
    O["more.abs.avg.%d" % p_] = "%.2f" % v_[p_].mean()
O["more.short.other"] = "%.2f" % (
    np.floor(short.drop(index=["coordinates", "visualization"])[100].min() * 100 + 1e-9) / 100
)
# the oracle of the main tables, which may also select one of the further methods for each mechanism
import re

T = open(W + "/results/results.tex").read()
for p_ in (100, 500):
    o_ = {}
    for l in T.split("\\defres{mech%d.rows}{" % p_)[1].split("\n\\defres{")[0].split("\n"):
        if " & " not in l or l.startswith("Average"):
            continue
        q_ = l.rstrip("\\").split(" & ")
        o_[q_[0].strip()] = float(re.sub(r"\\cellcolor\{\w+!\d+\}|\\textbf\{|\}", "", q_[-1]))
    f_ = g.loc[p_, [c for c in COL if c in g and c not in ("coordinates", "visualization")]].max(axis=1)
    e_ = np.array([max(o_[n], f_[n]) for n in f_.index])
    print(
        "oracle with the further methods, p =",
        p_,
        round(float(np.mean([o_[n] for n in f_.index])), 3),
        round(float(e_.mean()), 3),
    )
    O["more.oracle.%d" % p_] = "%.3f" % e_.mean()
R = []
if os.path.exists(C + "rmoreF4_0.csv") and os.path.exists(C + "graphF_0.csv"):
    f = wide("F", "auc", ["name", "value", "p", "rep"], "exam_F.csv")
    f = f[(f.value == 4) & (f.p == 100)]
    q = f.groupby("name").mean(numeric_only=True)
    print("features, data sets:", f.groupby("name").size().to_dict())
    print(Z(q).round(2).to_string())
    R += [
        t + " & " + " & ".join(show(Z(q.loc[[k]]).iloc[0])) + "\\\\"
        for k, t in (
            ("mean", "Means, $0.66$ standard deviations"),
            ("variance", "Variances, ratio $2.7$"),
            ("skewness", "Skewness, $\\pm0.82$"),
            ("dependence", "Dependence, $34\\%$ of the variance"),
        )
        if k in q.index
    ]
if os.path.exists(C + "graphHC_0.csv"):
    c = wide("C", "same", ["name", "rep"], "exam_C.csv").groupby("name").mean(numeric_only=True)
    print("computed variables\n", Z(c).round(2).to_string())
    R2 = [
        t + " & " + " & ".join(show(Z(c.loc[[k]]).iloc[0])) + "\\\\"
        for k, t in (
            ("a", "(a) No additional variables"),
            ("b", "(b) $100$ ratios"),
            ("c", "(c) $100$ weighted sums"),
            ("d", "(d) Strong signal"),
            ("e", "(e) Strong signal, $100$ copies"),
        )
        if k in c.index
    ]
    h = A[A.task == "H"].copy()
    h["value"] = h.value.replace({np.inf: 999.0})
    A = pd.concat([A[A.task != "H"], h])
    h = wide("H", "near", ["name", "value", "p", "rep"], "exam_H.csv").groupby("value").mean(numeric_only=True)
    print("tails\n", Z(h).round(2).to_string())
    O["more.computed"] = "\n".join([head % "Neighbors from the same group, computed variables (\\cref{tab:computed})"] + R2)
    O["more.tails"] = "\n".join(
        ("$t$ noise, %g degree%s of freedom" % (v, "s" if v > 1 else "") if v < 999 else "Normal noise")
        + " & "
        + " & ".join(show(Z(h.loc[[v]]).iloc[0]))
        + "\\\\"
        for v in h.index
    )
O["more.features"] = "\n".join([head % "AUC, two groups that differ in one feature (\\cref{fig:signals})"] + R)
x = A[A.task == "X"].groupby("method").auc.agg(["mean", "size"])
print("example of the introduction\n", x.round(3).to_string())
O["more.x.squares"] = "%.2f" % x.loc["PCA, squares", "mean"]
O["more.x.both"] = "%.2f" % x.loc["PCA, variables and squares", "mean"]
O["more.x.n"] = str(int(x.loc["PCA, squares", "size"]))
open(W + "/results/twelve_methods.tex", "w").write(
    "% written by table_twelve_methods.py; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    + "\n"
)
