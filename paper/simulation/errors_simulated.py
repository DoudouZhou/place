"""Reported and actual error of every observation on the simulated data sets of Section 4.3 (21 mechanisms, n = 200).   python -I errors_simulated.py PART PARTS P OUT.npz
Kept: for every data set the reported error, the actual error |T_i - S_i|^2, and the squared distance of the true position from the center (values per observation, no data).
"""

import os, sys, time

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[v] = "1"
W = os.environ["PLACE_DIR"]
part, parts, P, out = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
import numba, umap, numpy as np, importlib.util as iu


def load(name, f):
    s = iu.spec_from_file_location(name, f)
    m = iu.module_from_spec(s)
    sys.modules[name] = m
    s.loader.exec_module(m)
    return m


L = load("place_", W + "/place/place.py")
sys.path.insert(0, W)
sys.argv = ["mechanisms.py"]
E = load("mechanisms_", W + "/mechanisms.py")
import single_features as V  # the last three mechanisms
NET = W + "/.cache/got/place.npz"
K = ([k for k in E.keys_("M") if k[2] == P] + [("V", kind, P, b) for kind in V.KINDS for b in range(20)])[part::parts]
R = {}
t0 = time.time()
for j, k in enumerate(K):
    X, G, _, name, _ = (V.make if k[0] == "V" else E.make)(k)
    X = X[:, X.std(0) > 1e-12]
    r = L.fit(X, NET)
    n = len(X)
    Y = r.coordinates(n) if hasattr(r, "coordinates") else r.position(n)
    w, U = np.linalg.eigh(G)
    T = (U * np.sqrt(np.maximum(w, 0))) @ U.T
    l = np.sqrt((Y**2).sum(0))
    q = l > 1e-9
    S = (Y[:, q] / l[q]) @ Y[:, q].T  # S = sum of length_k v_k v_k', Y = v_k length_k
    R["%s|%d" % (name, k[3])] = np.stack([r.error, ((S - T) ** 2).sum(1), (T**2).sum(1)]).astype(np.float32)
    if j % 20 == 19 or j == len(K) - 1:
        np.savez_compressed(W + "/.cache/" + out, **R)
        print(j + 1, "of", len(K), "%.0f s" % (time.time() - t0), flush=True)
