"""Tables of Section 5 and of the supplement for the real data.   python table_real_data.py TAG        reads .cache/real_data/, writes results/real_data.tex and results/summary_real.txt"""

import os, sys, glob, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
D = W + "/.cache/real_data/"
TAG = sys.argv[1]
O = {}
info = []


def get(kind):
    a = [pd.read_csv(f) for f in glob.glob(D + f"rivals_{kind}_*.csv")]
    b = [pd.read_csv(f) for f in glob.glob(D + f"place_{TAG}_{kind}_*.csv")]
    return (pd.concat(a) if a else None), (pd.concat(b) if b else None)


def put(k, v, f="%.2f"):
    O[k] = v if isinstance(v, str) else f % v


def say(t, d):
    info.append(t + "\n" + (d if isinstance(d, str) else d.to_string()))


bold = lambda v, b, f: ("\\textbf{%s}" if round(v, int(f[2])) == round(b, int(f[2])) else "%s") % (f % v)


def show(a):
    """cells of one row: bold for the largest value, gray for values at least 0.1, 0.2, or 0.3 below it"""
    a = [round(float(x), 2) for x in a]
    b = max(a)
    return [
        (
            ""
            if b - x < 0.095
            else "\\cellcolor{%s}" % ("gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25")
        )
        + ("\\textbf{%.2f}" if x == b else "%.2f") % x
        for x in a
    ]


# ---------------------------------------------------------------- outcomes
SHOW = [
    ("PCA", "standardized"),
    ("MDS, Manhattan", "standardized"),
    ("t-SNE", "standardized"),
    ("t-SNE, Manhattan", "standardized"),
    ("UMAP", "standardized"),
    ("UMAP, Manhattan", "standardized"),
    ("Kernel-spectral embedding", "standardized"),
]
NAME = {
    "MDS, Manhattan": "MDS, Manhattan distance",
    "t-SNE": "t-SNE, Euclidean distance",
    "t-SNE, Manhattan": "t-SNE, Manhattan distance",
    "UMAP": "UMAP, Euclidean distance",
    "UMAP, Manhattan": "UMAP, Manhattan distance",
}
for kind, key in (("Q", "pred"), ("P", "first")):
    a, b = get(kind)
    if a is None or b is None:
        continue
    b = b[b.setting != "suggested number"]
    d = pd.concat([a, b])
    d["setting"] = d.setting.fillna("")
    d[["linear", "forest"]] = d[["linear", "forest"]].clip(lower=0.0)
    d["s"] = (d.linear + d.forest) / 2
    # a prediction that is less accurate than the mean explains no variance
    d["c"] = d.method + "|" + d.setting
    d["unit"] = d.name + "|" + d.outcome.astype(str)
    t = d.groupby(["unit", "c"]).s.mean().unstack()
    t = t.dropna()
    cl = np.array([u.endswith("|class") for u in t.index])
    riv = [c for c in t if not c.startswith(("PLACE", "No reduction"))]
    t["oracle"] = t[riv].max(axis=1)
    t.to_csv(W + f"/.cache/pred_units_{kind}.csv")
    say(f"{kind}: units {len(t)}, classes {cl.sum()}", t.round(3))
    say("mean", pd.DataFrame({"continuous": t[~cl].mean(), "categorical": t[cl].mean()}).round(4))
    per = d.groupby(["unit", "c", "d"]).s.mean().unstack([1, 2])
    say(
        "by number of coordinates, continuous",
        per[[u.endswith("|class") == False for u in per.index]].mean().unstack().round(3),
    )
    say(
        "by number of coordinates, categorical",
        per[[u.endswith("|class") for u in per.index]].mean().unstack().round(3),
    )

    def cells(c):
        r = []
        for m in (~cl, cl):
            z = t[m]
            best = max(z[f"{a_}|{b_}"].mean() for a_, b_ in SHOW + [("PLACE", "")])
            v = z[c].mean()
            e = z["PLACE|"] - z[c]
            r += [
                bold(v, best, "%.3f") if c not in ("oracle", "No reduction|") else "%.3f" % v,
                "" if c == "PLACE|" else "$%+.3f$ (%.3f)" % (e.mean(), e.sem()),
            ]
        return " & ".join(r)

    O[key + ".rows"] = (
        "\n".join(f"{NAME.get(m, m)} & {cells(m + '|' + s)}\\\\" for m, s in SHOW)
        + "\nPLACE & "
        + cells("PLACE|")
        + "\\\\\n\\midrule\nOracle (infeasible) & "
        + cells("oracle")
        + "\\\\\nNo reduction & "
        + cells("No reduction|")
        + "\\\\"
    )
    put(key + ".nc", str(int((~cl).sum())))
    put(key + ".ncl", str(int(cl.sum())))
    for k_, m_ in (("c", ~cl), ("k", cl)):  # averages for the text: c continuous, k categorical
        for v_, c_ in (
            ("pca", "PCA|standardized"),
            ("mds", "MDS, Manhattan|standardized"),
            ("tsne", "t-SNE|standardized"),
            ("umap", "UMAP|standardized"),
            ("kse", "Kernel-spectral embedding|standardized"),
            ("place", "PLACE|"),
            ("oracle", "oracle"),
            ("none", "No reduction|"),
        ):
            put(f"{key}.{k_}.{v_}", t[m_][c_].mean())
        e_ = t[m_]["PLACE|"] - t[m_]["PCA|standardized"]
        put(f"{key}.{k_}.gain", e_.mean(), "%.3f")
        put(f"{key}.{k_}.gainse", e_.sem(), "%.3f")
    fe = [f"{a_}|{b_}" for a_, b_ in SHOW]
    put(key + ".wins", str(int(min((t["PLACE|"] > t[c_]).sum() for c_ in fe))))
    gap = t[fe + ["PLACE|"]].max(axis=1).to_numpy()[:, None] - t[fe + ["PLACE|"]]
    put(key + ".short.place", np.ceil(gap["PLACE|"].max() * 100) / 100)
    put(
        key + ".short.other", np.floor(gap[fe].max().min() * 100) / 100
    )  # number of outcomes for which PLACE is better than each other method, and largest distance from the best method (rounded against PLACE)
    n = d.groupby("unit")[["n", "p"]].first()
    col = SHOW
    many = pd.Series([u.split("|")[0] for u in t.index]).value_counts()
    LAB = {
        "Ab_42": "amyloid",
        "hgt": "height",
        "wgt": "weight",
        "dsst": "cognition",
        "fev": "lung function",
    }  # data sets with several outcomes have one row for each of them
    name = lambda u: (lambda a_, o_: (a_.replace(" (class)", "") + (", " + LAB.get(o_, o_) if many[a_] > 1 else "")))(
        *u.split("|")
    )

    def line(u):
        v = [t.loc[u, f"{a_}|{b_}"] for a_, b_ in col] + [t.loc[u, "PLACE|"]]
        return (
            f"{name(u)} & {n.loc[u, 'n']} & {n.loc[u, 'p']} & "
            + " & ".join(show(v))
            + " & %.2f & %.2f\\\\" % (t.loc[u, "oracle"], t.loc[u, "No reduction|"])
        )

    U = lambda m: sorted(t.index[m])
    O[key + ".list"] = "\n".join(line(u) for u in U(~cl)) + "\n\\midrule\n" + "\n".join(line(u) for u in U(cl))

# ---------------------------------------------------------------- groups
DEF = [
    ("PCA", "standardized, parallel analysis"),
    None,
    ("MDS, Manhattan", "standardized, 2"),
    ("t-SNE", "standardized, 30"),
    ("t-SNE, Manhattan", "standardized, 30"),
    ("UMAP", "standardized, 15"),
    ("UMAP, Manhattan", "standardized, 15"),
    ("Kernel-spectral embedding", "standardized, 0.5, eigenvectors 2 to 3"),
    ("Meta-visualization", "standardized"),
    None,
]
COL = [f"{x[0]} | {x[1]}" if x else ("coordinates", "visualization")[i > 1] for i, x in enumerate(DEF)]


def groups(kind, score, by, names, key, avg):
    a, b = get(kind)
    if a is None or b is None:
        return
    a = a[~a.method.isin(["Euclidean distance", "Manhattan distance", "t-SNE after removal"])].copy()
    a["c"] = a.method + " | " + a.setting
    b = b.copy()
    b["method"] = b["method"].replace({"coordinates": "all axes", "suggested number": "coordinates"})
    b["c"] = b.method
    t = (
        pd.concat([a, b])
        .pivot_table(index=["source", "name", "i"], columns="c", values=score)
        .dropna(subset=["coordinates"])
    )
    riv = [c for c in t if " | " in c]
    g = t.groupby(by).mean()
    g["oracle"] = g[riv].max(axis=1)
    g["who"] = g[riv].idxmax(axis=1)
    say(f"{kind}: {len(t)}", g[COL + ["two coordinates", "all axes", "oracle", "who"]].round(3))
    say("average over the comparisons", t[COL].mean().round(4))
    say("best single setting", t[riv].mean().sort_values(ascending=False).head(6).round(3))
    R = b.groupby(by).recovered.mean()
    say("reported proportion", R.round(3))
    row = lambda n, v, extra="": n + extra + " & " + " & ".join(show([v[c] for c in COL])) + " & %.2f\\\\" % v["oracle"]
    m = t[COL].mean()
    m["oracle"] = np.average(g.oracle, weights=t.groupby(by).size().reindex(g.index))
    O[key + ".rows"] = "\n".join(
        row(
            n,
            g.loc[k],
            (
                (" & %d" % (t.reset_index()[by] == k).sum())
                if avg
                else " & %d & %d" % tuple(b[b[by] == k][["n", "p"]].iloc[0])
            ),
        )
        for k, n in names.items()
        if k in g.index
    ) + ("\n\\midrule\n" + row("All", m, " & %d" % len(t)) if avg else "")
    [
        put(f"{key}.all.{c}", m[k])
        for c, k in zip(("pca", "place", "mds", "tsne", "tsne1", "umap", "umap1", "kse", "meta", "placev"), COL)
    ]
    e = t.coordinates - t["Meta-visualization | standardized"]
    put(key + ".gain.meta", "$%+.3f$ (%.3f)" % (e.mean(), e.sem()))
    e = t.coordinates - t[COL[0]]
    put(key + ".gain.pca", "$%+.3f$ (%.3f)" % (e.mean(), e.sem()))
    e = t.visualization - t["t-SNE | standardized, 30"]
    put(key + ".gain.tsne", "$%+.3f$ (%.3f)" % (e.mean(), e.sem()))
    [put(f"{key}.rec.{str(k).replace(' ', '').replace(',', '')}", v) for k, v in R.items()]
    [put(f"{key}.sug.{str(k).replace(' ', '').replace(',', '')}", v) for k, v in g["all axes"].items()]


groups(
    "R",
    "auc",
    "source",
    {
        "engine": "Engine",
        "machine": "Bearings",
        "brain, person": "Brain, persons",
        "brain, hand": "Brain, hands",
        "speakers": "Speakers",
        "sounds": "Sounds",
    },
    "sigreal",
    True,
)
groups(
    "U",
    "same",
    "name",
    {
        "digits": "Digits",
        "fashion": "Clothes",
        "COIL20": "Objects",
        "ORL": "Faces",
        "texts": "Books",
        "cell cycle": "Cell cycle",
        "time course": "Stem cells",
    },
    "public",
    False,
)
open(W + "/results/real_data.tex", "w").write(
    "% written by table_real_data.py; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    + "\n"
)
open(W + "/results/summary_real.txt", "w").write("\n\n".join(info))
print("\n\n".join(info))
