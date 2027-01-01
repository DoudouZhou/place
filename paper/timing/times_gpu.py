"""Computing times of PLACE on a graphics card for the table in the supplement.   python times_gpu.py OUT.json [cuda|cpu]
Wall-clock times in seconds; the first call is not timed.  The time does not depend on the values of the parameters, so the file also runs with random parameters;
the visualization is then computed from the ten leading principal components instead of the coordinates of the network.
"""

import os, sys, time, json

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import numpy as np, torch
from place_dr import fit
import place_dr.place as N

DEV = sys.argv[2] if len(sys.argv) > 2 else "cuda"
O = dict(device=torch.cuda.get_device_name(0) if DEV == "cuda" else "cpu", torch=torch.__version__, rows=[])
S = (
    (300, 100, 5),
    (900, 100, 5),
    (1000, 1000, 3),
    (1000, 10000, 1),
    (2000, 100, 2),
    (5000, 100, 1),
    (10000, 100, 1),
    (10000, 1000, 1),
)
if len(sys.argv) > 3:
    S = tuple(tuple(map(int, a.split("x"))) for a in sys.argv[3].split(","))


def sync():
    torch.cuda.synchronize() if DEV == "cuda" else None


def pc(X):
    Z = N._z(X)
    w, V = np.linalg.eigh(Z.T @ Z) if Z.shape[1] <= len(Z) else np.linalg.eigh(Z @ Z.T)
    return Z @ V[:, ::-1][:, :10] if Z.shape[1] <= len(Z) else V[:, ::-1][:, :10] * np.sqrt(np.maximum(w[::-1][:10], 0))


r = np.random.default_rng(5)
f = fit(r.normal(size=(300, 100)), device=DEV)
f._Y = pc(r.normal(size=(300, 100)))
f._back = np.arange(300)
f.map()
for n, p, reps in S:
    A, B = [], []
    for _ in range(reps):
        X = r.normal(size=(n, 3)) @ r.normal(size=(3, p)) + r.normal(size=(n, p))
        sync()
        c = time.perf_counter()
        f = fit(X, device=DEV)
        sync()
        A.append(time.perf_counter() - c)
        f._Y = pc(X)
        f._Y = f._Y * np.sqrt(n / (f._Y**2).sum())
        f._back = np.arange(n)
        sync()
        c = time.perf_counter()
        f.map()
        sync()
        B.append(time.perf_counter() - c)
    O["rows"].append(
        dict(
            n=n,
            p=p,
            coordinates=float(np.mean(A)),
            map=float(np.mean(B)),
            gb=torch.cuda.max_memory_allocated() / 2**30 if DEV == "cuda" else None,
        )
    )
    print(O["rows"][-1], flush=True)
    json.dump(O, open(sys.argv[1], "w"), indent=1)
print("DONE", flush=True)
