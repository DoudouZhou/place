"""Numbers of the example in the introduction.   python -I table_example.py RIVALS.npz PLACE.npz   -> results/ex.tex"""

import os, sys, numpy as np

W = os.environ.get("PLACE_DIR", ".")
a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
n = min(len(a["auc"]), len(b["auc"]))
assert len(a["auc"]) == len(b["auc"]), (len(a["auc"]), len(b["auc"]))
A = dict(zip([str(x) for x in a["names"]], a["auc"].mean(0)))
B = dict(zip([str(x) for x in b["names"]], b["auc"].mean(0)))
man = [k for k in A if "Manhattan" in k]
euc = [k for k in A if k not in man and k != "likelihood ratio"]
assert len(man) == 3 and len(euc) == 11
O = {
    "ex.n": {5: "five", 10: "ten"}.get(n, str(n)),
    "ex.euc.lo": min(A[k] for k in euc),
    "ex.euc.hi": max(A[k] for k in euc),
    "ex.man.lo": min(A[k] for k in man),
    "ex.man.hi": max(A[k] for k in man),
    "ex.place": B["PLACE"],
    "ex.place.coord": B["PLACE, coordinates"],
    "ex.place.all": B["PLACE, all axes"],
    "ex.lr": A["likelihood ratio"],
}
open(W + "/results/ex.tex", "w").write(
    "% written by table_example.py\n"
    + "".join("\\defres{%s}{%s}\n" % (k, v if isinstance(v, str) else "%.2f" % v) for k, v in O.items())
)
print({k: v if isinstance(v, str) else round(float(v), 3) for k, v in O.items()})
print("one by one", b["auc"].round(2).tolist())
