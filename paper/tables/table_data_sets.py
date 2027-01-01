"""Stability and prediction for all 46 public data sets (Figure 3, Table S11, and the numbers in Sections 5.1 and 5.3).   python table_data_sets.py
Also the relation between the reported proportion of the position and the stability.  Joins the results of outcomes.py (stable_p_chosen.csv and pred_units_Q.csv, written by table_stability.py and table_real_data.py) and of further_data_sets.py.
Writes .cache/stable_46.csv and .cache/prediction_46.csv, which are also read by draw_final.py and table_analyses.py, and results/data_sets.tex."""

import os, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
O = {}
TWICE = "mental tests, school (class)"  # the same data as "mental tests, age" with another outcome
NEW = {
    "Guerry": "French departments", "University": "British universities", "kommos": "ceramics",
    "votes.repub": "Republican votes", "MockJury": "mock jury", "basketball": "basketball players",
    "Sonar": "sonar signals", "visnights": "visitor nights", "vargas.wheat1.traits": "wheat traits",
    "smartpill": "motility capsule", "HC": "heating systems", "fandango": "movie ratings", "Bornholm": "grave goods",
    "bomregions2021": "climate", "hepatoCellular": "liver cancer", "bmt": "bone marrow transplants",
    "Libras": "sign language", "OCC1950": "occupations", "weather_australia": "weather",
    "blood_storage": "blood transfusions",
}  # fmt: skip
new = pd.read_csv(C + "further_data_sets.csv")
info = pd.concat([pd.read_csv(C + "stable_p.csv")[["name", "n", "p"]], new[["name", "n", "p"]]]).drop_duplicates("name").set_index("name")

# stability
a = pd.read_csv(C + "stable_p_chosen.csv").replace({"method": {"PLACE, coordinates": "PLACE"}})
a = a[a.name != TWICE][["name", "method", "kept"]]
b = new[new.measure == "stability"].rename(columns={"value": "kept"})[["name", "method", "kept"]]
S = pd.concat([a, b]).pivot_table(index="name", columns="method", values="kept")
S.stack().rename("kept").reset_index().replace({"method": {"PLACE": "PLACE, coordinates"}}).to_csv(C + "stable_46.csv", index=False)
two = [c for c in S if c not in ("PCA", "PLACE", "PLACE, visualization")]
shown = [c for c in two if c not in ("t-SNE, Manhattan", "UMAP, Manhattan")]  # the methods in Table S11
m = S.mean()
O["stab.n"] = str(len(S))
for k, v in (("place", m["PLACE"]), ("pca", m["PCA"]), ("placev", m["PLACE, visualization"]), ("other2", m[two].max())):
    O[f"stab.p.avg.{k}"] = "%.2f" % v
O["stab.all.wins"] = str(int((S["PLACE"] > S[shown + ["PCA"]].max(axis=1)).sum()))
O["stab.all.winsv"] = str(int((S["PLACE, visualization"] > S[shown].max(axis=1)).sum()))

# the proportion of the position that PLACE reports for the original data, and the proportion of the neighbors that it keeps (Section 5.1, Figure S3)
a = pd.concat([pd.read_csv(C + f"suggest_stab_{i}.csv") for i in (0, 1)])
a = a[(a.M == "p") & (a.method == "suggested number")]
b = new[(new.measure == "stability") & (new.method == "PLACE")]
r = pd.concat([a[["name", "recovered"]], b[["name", "recovered"]]]).drop_duplicates("name").set_index("name").recovered
Q = pd.DataFrame(dict(reported=r.reindex(S.index), kept=S["PLACE"], largest=S.max(axis=1)))
assert Q.notna().all().all()
Q.to_csv(C + "reported_46.csv")
O["rep.rank"] = "%.2f" % Q.reported.corr(Q.kept, method="spearman")
O["rep.high"] = "%.2f" % Q.kept[Q.reported >= 0.8].mean()
O["rep.low"] = "%.2f" % Q.kept[Q.reported < 0.5].mean()
k = Q.reported.idxmin()  # the data set for which PLACE reports the smallest proportion, and the largest value of all methods for it
O["rep.min"] = "%.2f" % Q.reported[k]
O["rep.max"] = "%.2f" % (np.ceil(100 * Q.largest[k]) / 100)

# prediction, averaged over 2, 5, and 10 dimensions and over the two prediction methods, where negative values are set to zero
SHORT = {"MDS, Manhattan": "MDS", "t-SNE, Manhattan": "t-SNE, Manhattan", "Kernel-spectral embedding": "KSE"}
t = pd.read_csv(C + "pred_units_Q.csv", index_col=0)
t = t[[c for c in t if c.endswith("|standardized") or c in ("PLACE|", "No reduction|")]]
t.columns = [SHORT.get(c.split("|")[0], c.split("|")[0]) for c in t]
t["categorical"] = [u.endswith("|class") for u in t.index]
t.index = [u.split("|")[0] for u in t.index]
q = new[new.measure == "prediction"].assign(value=lambda d: d.value.clip(lower=0))
u = q.pivot_table(index="name", columns="method", values="value")
u["categorical"] = q.groupby("name").categorical.first()
P = pd.concat([t, u])
P.to_csv(C + "prediction_46.csv")
k = P.categorical.astype(bool)
O["all.nc"], O["all.ncl"] = str(int((~k).sum())), str(int(k.sum()))
for a, w in (("c", ~k), ("k", k)):
    g = (P.PLACE - P.PCA)[w].astype(float)
    O[f"real46.{a}.gain"], O[f"real46.{a}.gainse"] = "%.3f" % g.mean(), "%.3f" % (g.std(ddof=1) / np.sqrt(len(g)))
    for b, c in (("place", "PLACE"), ("pca", "PCA"), ("mds", "MDS"), ("tsne", "t-SNE"), ("umap", "UMAP"), ("kse", "KSE")):
        O[f"all.{a}.{b}"] = "%.2f" % P[c][w].astype(float).mean()

# Table S11
KEPT = ["PCA", "PLACE", "MDS", "t-SNE", "UMAP", "KSE", "Meta", "PLACE, visualization"]
PRED = ["PCA", "PLACE", "MDS", "t-SNE", "UMAP", "KSE"]


def cells(v):
    v = [round(float(x), 2) for x in v]
    b = max(v)
    color = lambda x: "gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25"
    return " & ".join(("" if b - x < 0.095 else "\\cellcolor{%s}" % color(x)) + ("\\textbf{%.2f}" if x == b else "%.2f") % x for x in v)


def part(title, names):
    L = ["\\multicolumn{%d}{l}{\\emph{%s}}\\\\" % (3 + len(KEPT) + len(PRED), title)]
    for n in sorted(names, key=lambda n: NEW.get(n, n.replace(" (class)", "")).lower()):
        kept = cells(S.loc[n, KEPT]) if n != TWICE else " & ".join([""] * len(KEPT))
        label = NEW[n] + "$^*$" if n in NEW else n.replace(" (class)", "")
        L.append(f"{label} & {info.n[n]} & {info.p[n]} & {kept} & {cells(P.loc[n, PRED])}\\\\")
    s = S.loc[[n for n in names if n != TWICE], KEPT].mean()
    return L + ["\\addlinespace[1.5pt]", f"Average & & & {cells(s)} & {cells(P.loc[names, PRED].astype(float).mean())}\\\\"]


L = part("Continuous outcomes", list(P.index[~k])) + ["\\addlinespace[3pt]"] + part("Categorical outcomes", list(P.index[k]))
L += ["\\midrule", f"All data sets & & & {cells(S[KEPT].mean())} & " + " & ".join([""] * len(PRED)) + "\\\\"]
O["real46.rows"] = "\n".join(L)
open(W + "/results/data_sets.tex", "w").write("% written by table_data_sets.py\n" + "".join("\\defres{%s}{%s}\n" % v for v in O.items()))
print({a: b for a, b in O.items() if a != "real46.rows"})
