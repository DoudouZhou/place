"""Meta-visualization with candidates from all standardized variables instead of the first 50 principal components: 18 mechanisms (p = 100, 500, four data sets each) and the public data sets with at most 1500 observations."""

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
t0 = time.time()
src = open(W + "/mechanisms.py").read()
s = src[src.index("def meta(X):") : src.index("def rivals(k):")]
a = "C = pcs(X)[0][:, :50]"
assert a in s
ns = dict(E.__dict__)
exec(s.replace(a, "C = pcs(X)[0]").replace("def meta", "def meta_all"), ns)
meta_all = ns["meta_all"]


def save():
    pd.DataFrame(R).to_csv(W + "/.cache/meta_visualization_input.csv", index=False)
    print(len(R) // 2, "%.0f s" % (time.time() - t0), flush=True)


for i in range(7):
    X, y, name, _ = g.data("U", i)
    if len(X) > 1500:
        continue
    Z = E.z01(X)
    R += [
        dict(task="U", name=name, p=X.shape[1], method=m, v=E.judge(Y=np.asarray(f(Z), float), g=y)["same"])
        for m, f in (("50 components", E.meta), ("all variables", meta_all))
    ]
    save()
K = [k for k in E.keys_("M") if k[3] < 4]
for j, k in enumerate(K):
    X, G, y, name, value = E.make(k)
    Z = E.z01(X[:, X.std(0) > 1e-12])
    T = E.true(G)
    R += [
        dict(task="M", name=name, p=k[2], method=m, v=E.judge(Y=np.asarray(f(Z), float), **T)["near"])
        for m, f in (("50 components", E.meta), ("all variables", meta_all))
    ]
    if j % 12 == 11:
        save()
save()
d = pd.DataFrame(R)
print(d.pivot_table(index=["task", "p"], columns="method", values="v").round(3).to_string())
