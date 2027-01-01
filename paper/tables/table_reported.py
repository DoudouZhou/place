"""Reported and actually recovered proportion of the latent position for the 18 mechanisms.   python table_reported.py PLACE_1.npz      writes results/cal.tex"""

import os, sys, re, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
z = np.load(sys.argv[1], allow_pickle=False)
i = z["place_M/recovered/i"]
k = list(z["place_M/recovered/c"]).index("0|coordinates")
assert (z["place_M/true/i"] == i).all()
R = pd.DataFrame([s.split("|") for s in i], columns=["task", "name", "value", "n", "p", "rep"])
R["p"] = R.p.astype(int)
R["rep_"] = z["place_M/recovered"][:, k].astype(float)
R["rec"] = z["place_M/true"][:, k].astype(float)
ERR = ["Only the variance", "Only the skewness", "Only the tails"]
F47 = (C if "C" in globals() else W + "/.cache/") + "single_features_place.csv"
if os.path.exists(F47):
    v = pd.read_csv(F47)
    v = v[v.method == "coordinates"]
    R = pd.concat([R, v.assign(rep_=v.recovered, rec=v["true"])[["name", "value", "n", "p", "rep", "rep_", "rec"]]], ignore_index=True)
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
assert set(ORDER) == set(R.name) and len(ORDER) in (18, 21), (len(ORDER), set(R.name) - set(ORDER))
m = R.groupby(["name", "p"])[["rep_", "rec"]].mean()
f = lambda n: n + " & " + " & ".join("%.2f & %.2f" % tuple(m.loc[(n, p)]) for p in (100, 500))
A, B, C_ = [f(n) for n in ORDER if n not in OUT and n not in ERR], [f(n) for n in ORDER if n in OUT], [f(n) for n in ORDER if n in ERR]
head = lambda t: "\\multicolumn{5}{@{}l}{\\emph{%s}}" % t
h_ = 11 if C_ else 9
left = [head("Covered by the training distribution")] + A[:h_]
right = A[h_:] + [head("Not covered by the training distribution")] + B + ([head("Only one feature other than the mean")] + C_ if C_ else [])
assert len(left) == len(right), (len(left), len(right))
O = {
    "calm.rows": "\n".join(a + " & & " + b + "\\\\" for a, b in zip(left, right)),
    "calm.max": "%.2f" % (m.rep_ - m.rec).abs().max(),
    "calm.single": "%.2f" % (R.rep_ - R.rec).abs().mean(),
}
w_ = (m.rep_ - m.rec).abs().idxmax()  # the mechanism with the largest difference is named in the text
print("largest difference:", w_)
O["calm.worst.rep"], O["calm.worst.rec"] = "%.2f" % m.rep_[w_], "%.2f" % m.rec[w_]
for p in (100, 500):
    O["calm.max.%d" % p] = "%.2f" % (m.rep_ - m.rec).xs(p, level="p").abs().max()
for a, s in (("in", ~R.name.isin(OUT)), ("out", R.name.isin(OUT))):
    q = R[s]
    O[f"calm.{a}.rep"] = "%.2f" % q.rep_.mean()
    O[f"calm.{a}.rec"] = "%.2f" % q.rec.mean()
    O[f"calm.{a}.single"] = "%.3f" % (q.rep_ - q.rec).abs().mean()
    O[f"calm.{a}.max"] = "%.2f" % (q.groupby(["name", "p"])[["rep_", "rec"]].mean().diff(axis=1).rec).abs().max()
open(W + "/results/cal.tex", "w").write(
    "% written by table_reported.py; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    + "\n"
)
print(open(W + "/results/cal.tex").read())
