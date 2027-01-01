"""Collects the results of mechanisms.py and further_settings.py in the compact form that the programs in `tables` read.

    python pack.py place OUT.npz FILE.csv [FILE.csv ..]        files of "mechanisms.py place" or "further_settings.py place"
    python pack.py rivals OUT.npz FILE.csv [FILE.csv ..]       files of "mechanisms.py rivals"

The results of the paper are results/place_1.npz (task M), place_2.npz (tasks H, C, F), place_3.npz (tasks G, K, N, P, S), and rivals_compact.npz (tasks M, H, C, F).
"""

import sys
import numpy as np
import pandas as pd

mode, out, files = sys.argv[1], sys.argv[2], sys.argv[3:]
O = {}
text = lambda t: np.array(["|".join(map(str, k)) for k in t])
for f in files:
    d = pd.read_csv(f)
    task = d.task.iloc[0]
    if mode == "place":
        d["net"] = "0"
        I = [c for c in ("task", "name", "value", "key", "n", "p", "rep") if c in d]
        name = ("more_" if "key" in d else "place_") + task
        for m in [c for c in d.columns if c not in (*I, "net", "method") and d[c].notna().any()]:
            w = d.dropna(subset=[m]).pivot(index=I, columns=["net", "method"], values=m)
            O.update({f"{name}/{m}": w.to_numpy(np.float32), f"{name}/{m}/i": text(w.index), f"{name}/{m}/c": text(w.columns)})
        O[f"{name}/I"] = np.array(I)
    else:
        I = ["name", "value", "p", "rep"]
        d["value"] = d.value.replace(np.inf, 999.0)  # normal noise in task H
        d["column"] = d.method + " | " + d.setting + np.where(d.default, " | default", "")
        for m in dict(M=["near", "rho2"], H=["near", "rho2"], C=["same"], F=["auc"])[task]:
            w = d.pivot(index=I, columns="column", values=m)
            O[f"{task}_{m}"] = w.to_numpy(np.float32)
        O.update({f"{task}_index": text(w.index), f"{task}_columns": np.array(w.columns, dtype=str)})
np.savez_compressed(out, **O)
print(out, len(O), "arrays")
