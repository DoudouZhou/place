"""Data sets that are divided into parts, and computing times on one core.   python -I parts_and_times.py NET.npz OUT.json"""

import os, sys, time, json, warnings, importlib.util as iu

for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
warnings.simplefilter("ignore")
import numpy as np

W = os.environ.get("PLACE_DIR", ".")
s = iu.spec_from_file_location("place_", W + "/place/place.py")
L = iu.module_from_spec(s)
sys.modules["place_"] = L
s.loader.exec_module(L)
NET = sys.argv[1]
O = {}
rho = lambda Y, Z: (
    lambda Y, Z: np.linalg.svd(Y.T @ Z, compute_uv=False).sum() ** 2 / ((Y**2).sum() * (Z**2).sum())
)(Y - Y.mean(0), Z - Z.mean(0))


def save():
    json.dump(O, open(sys.argv[2], "w"), indent=1)


r = np.random.default_rng(0)
L.fit(r.normal(size=(40, 20)), path=NET).map()
T = []  # compiled first, not timed
OLD = os.environ.get("TIMES")  # computing times that were measured before with a network of the same size
for n, p in (() if OLD else ((300, 100), (900, 100), (1000, 1000))):
    X = r.normal(size=(n, 3)) @ r.normal(size=(3, p)) + r.normal(size=(n, p))
    c = time.process_time()
    f = L.fit(X, path=NET, rows=1000)
    a = time.process_time() - c
    c = time.process_time()
    f.map()
    b = time.process_time() - c
    T.append((n, p, round(a, 1), round(b, 1)))
    print(*T[-1], flush=True)
O["times"] = json.load(open(OLD))["times"] if OLD else T
save()
r = np.random.default_rng(21)
R = []
for b in range(4):
    Z = r.normal(size=(900, 4))
    B = r.normal(size=(4, 100))
    X = Z @ B + 1.2 * r.normal(size=(900, 100))
    w = L.fit(X, path=NET)
    q = L.fit(X, path=NET, rows=450, anchors=250)
    R.append(
        (
            rho(w._Y[w._back], Z),
            rho(q._Y[q._back], Z),
            rho(w._Y[w._back], q._Y[q._back]),
            w.recovered,
            q.recovered,
            w.d,
            q.d,
        )
    )
    print(b, *[round(float(x), 4) for x in R[-1]], flush=True)
    O["parts"] = np.array(R, float).tolist()
    save()
print("mean", np.round(np.mean(R, 0), 4), "DONE", flush=True)
