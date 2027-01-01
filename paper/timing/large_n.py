"""Computing time, memory and accuracy of PLACE for data sets with 2000 to 10,000 observations on one core.   python large_n.py OUT.json"""

import os, sys, time, json, resource

for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np, importlib.util as iu

W = os.environ["PLACE_DIR"]
s = iu.spec_from_file_location("place_", W + "/place/place.py")
L = iu.module_from_spec(s)
sys.modules["place_"] = L
s.loader.exec_module(L)
NET = W + "/.cache/got/place.npz"
rho = lambda Y, Z: (
    lambda Y, Z: np.linalg.svd(Y.T @ Z, compute_uv=False).sum() ** 2 / ((Y**2).sum() * (Z**2).sum())
)(Y - Y.mean(0), Z - Z.mean(0))
gb = lambda: round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)
r = np.random.default_rng(5)
L.fit(r.normal(size=(40, 20)), path=NET).map()
O = []  # compiled first, not timed
for n, p in ((2000, 100), (5000, 100), (10000, 100)):
    Z = r.normal(size=(n, 3))
    X = Z @ r.normal(size=(3, p)) + r.normal(size=(n, p))
    c = time.process_time()
    f = L.fit(X, path=NET)
    a = time.process_time() - c
    q = dict(
        n=n,
        p=p,
        coordinates=round(a, 1),
        agreement=round(float(rho(f._Y[f._back], Z)), 4),
        recovered=round(f.recovered, 4),
        d=f.d,
        gb=gb(),
    )
    O.append(q)
    print(q, flush=True)
    json.dump(O, open(sys.argv[1], "w"))
    c = time.process_time()
    f.map()
    q["map"] = round(time.process_time() - c, 1)
    q["gb_map"] = gb()
    print(q, flush=True)
    json.dump(O, open(sys.argv[1], "w"))
