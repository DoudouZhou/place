"""Reported and actual errors of single observations.   python table_errors.py      writes results/err.tex and the values of the figure
simulated: obserr_sim_*.npz of errors_simulated.py (21 mechanisms, p = 100);  real: obserr_halves*.npz of errors_real.py (two halves of the variables of public data sets)
"""

import os, glob, numpy as np, pandas as pd

W = os.environ["PLACE_DIR"]
C = W + "/.cache/"
D = {}
O = {}
for f in sorted(glob.glob(C + "obserr_sim_[012].npz")):
    q = np.load(f)
    D.update({k: q[k].astype(float) for k in q.files})
R = pd.concat(
    [pd.DataFrame(dict(name=k.split("|")[0], set=k, reported=v[0], actual=v[1])) for k, v in D.items()],
    ignore_index=True,
)
assert R.name.nunique() == 21 and R.set.nunique() == 420
R["g"] = pd.qcut(R.reported, 10, labels=False)
a = R.groupby("g")[["reported", "actual"]].mean()
a.to_csv(C + "obserr_fig_all.csv")
R["g1"] = R.groupby("name").reported.transform(lambda v: pd.qcut(v.rank(method="first"), 10, labels=False))
R.groupby(["name", "g1"])[["reported", "actual"]].mean().to_csv(C + "obserr_fig_mech.csv")
f2 = lambda v: "%.3f" % v if v < 0.01 else "%.2f" % v
O.update(
    {
        "err.n": "{:,}".format(len(R)).replace(",", "{,}"),
        "err.low.rep": f2(a.reported.iloc[0]),
        "err.low.act": f2(a.actual.iloc[0]),
        "err.high.rep": f2(a.reported.iloc[-1]),
        "err.high.act": f2(a.actual.iloc[-1]),
    }
)


def fifths(e, m):
    g = pd.qcut(pd.Series(e).rank(method="first"), 5, labels=False)
    q = pd.DataFrame(dict(g=g, e=np.asarray(e) / np.mean(e), m=np.asarray(m) / np.mean(m))).groupby("g").mean()
    return q


S = pd.concat([fifths(q.reported.to_numpy(), q.actual.to_numpy()) for _, q in R.groupby("set")]).groupby("g").mean()
O["err.ratio.rep"] = "%.1f" % (S.e[4] / S.e[0])
O["err.ratio.act"] = "%.1f" % (S.m[4] / S.m[0])
O["err.rank"] = "%.2f" % np.mean([q.reported.corr(q.actual, "spearman") for _, q in R.groupby("set")])
O["err.mean.rep"] = "%.3f" % R.reported.mean()
O["err.mean.act"] = "%.3f" % R.actual.mean()
H, L = {}, []
for f in sorted(glob.glob(C + "obserr_halves*.npz")):
    q = np.load(f)
    H.update({k: q[k] for k in q.files})
N = {"time course": "stem cells", "ORL": "faces", "texts": "books", "COIL20": "objects", "fashion": "clothes"}
for k, v in H.items():
    e, s, m = v[0], v[1], v[2]
    n = k.split("|")[0].replace(" (class)", "")
    L.append(
        fifths(e, m)
        .assign(name=N.get(n, n), split=k.split("|")[1], rank=pd.Series(e).corr(pd.Series(m), "spearman"), n=len(e))
        .reset_index()
    )
L = pd.concat(L)
B = L.groupby(["name", "g"])[["e", "m"]].mean()
B.to_csv(C + "obserr_fig_real.csv")
r = L.groupby(["name", "split"])["rank"].first()
rr = r.groupby("name").mean()
av = L.groupby(["name", "g"])[["e", "m"]].mean().groupby("g").mean()
O.update(
    {
        "err.real.n": {8: "eight", 9: "nine"}.get(len(rr), str(len(rr))),
        "err.real.rank": "%.2f" % rr.mean(),
        "err.real.min": "%.2f" % rr.min(),
        "err.real.max": "%.2f" % rr.max(),
        "err.real.ratio.rep": "%.1f" % (av.e[4] / av.e[0]),
        "err.real.ratio.act": "%.1f" % (av.m[4] / av.m[0]),
    }
)
open(W + "/results/err.tex", "w").write(
    "% written by table_errors.py; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    + "\n"
)
print(open(W + "/results/err.tex").read())
print(rr.round(2).to_string())
print("smallest rank correlation of a single division %.2f, number of divisions %d" % (r.min(), len(r)))
print("increasing in every data set:", {n: bool(np.all(np.diff(q.m) > 0)) for n, q in B.reset_index().groupby("name")})
