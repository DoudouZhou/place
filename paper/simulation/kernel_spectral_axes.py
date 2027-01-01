"""Kernel-spectral embedding with different eigenvectors on the 18 mechanisms (p = 100, 500), two groups that differ in one feature (p = 100), and the public data sets."""

import os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
import numba, umap, numpy as np, pandas as pd, types

sys.argv = ["real_data.py"]
g = types.ModuleType("real_data_")
g.__file__ = W + "/real_data.py"
sys.modules["real_data_"] = g
exec(compile(open(W + "/real_data.py").read(), g.__file__, "exec"), g.__dict__)
E = g.E
R = []


def two(Z):
    Q = E.kse(Z, 0.5)
    return {"1 and 2": Q[:, :2], "2 and 3": Q[:, 1:3], "1 to 3": Q[:, :3]}


for k in [k for k in E.keys_("M") if k[3] < 10]:
    X, G, y, name, value = E.make(k)
    X = X[:, X.std(0) > 1e-12]
    T = E.true(G)
    R += [dict(task="M", name=name, p=k[2], method=m, v=E.judge(Y=Y, **T)["near"]) for m, Y in two(E.z01(X)).items()]
for k in [k for k in E.keys_("F") if k[3] < 10 and k[2] == 100]:
    X, G, y, name, value = E.make(k)
    R += [
        dict(task="F", name=f"{name} {value}", p=k[2], method=m, v=E.judge(Y=Y, g=y)["auc"])
        for m, Y in two(E.z01(X)).items()
    ]
D = lambda: pd.DataFrame(R)
for i in range(7):
    X, y, name, _ = g.data("U", i)
    R += [
        dict(task="U", name=name, p=X.shape[1], method=m, v=E.judge(Y=Y, g=y)["same"]) for m, Y in two(E.z01(X)).items()
    ]
d = D()
d.to_csv(W + "/.cache/kernel_spectral_axes.csv", index=False)
for t, by in (("M", "p"), ("F", "task"), ("U", "name")):
    print(d[d.task == t].pivot_table(index=by, columns="method", values="v").round(3).to_string())
