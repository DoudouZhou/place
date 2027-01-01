"""Tables and numbers of Section 4 and of the supplement for the simulation studies.
python table_simulation.py NET FILE.npz [FILE.npz ..]          results of mechanisms.py for PLACE; NET: 0        writes results/results.tex, .cache/fig/signals.npz, results/summary.txt
"""

import os, sys, json, numpy as np, pandas as pd

W = os.environ.get("PLACE_DIR", ".")
C = W + "/.cache/"
NET = sys.argv[1]
PL = MO = None
O = {}
info = []


def put(k, v, f="%.2f"):
    v = v if isinstance(v, str) else f % v
    O[k] = "0." + "0" * (len(v) - 3) if v.startswith("-0.") and float(v) == 0 else v


up = lambda v: np.ceil(v * 100 - 1e-9) / 100  # upper bounds are rounded upwards
two = lambda v: "%.2f" % v if round(v, 2) != 0 else "0.00"
diff = lambda d: "$%+.3f$ (%.3f)" % (d.mean(), d.sem())


def show(a, best=None):
    """cells of one row: bold for the largest value, gray for values at least 0.1, 0.2, or 0.3 below it"""
    a = [round(float(x), 2) for x in a]
    b = max(a) if best is None else best
    return [
        (
            ""
            if b - x < 0.095
            else "\\cellcolor{%s}" % ("gray!12" if b - x < 0.195 else "gray!26" if b - x < 0.295 else "red!25")
        )
        + ("\\textbf{%.2f}" if x == b else "%.2f") % x
        for x in a
    ]


def say(t, d):
    info.append(t + "\n" + (d if isinstance(d, str) else d.to_string()))


# ---------------------------------------------------------------- the competing methods
Q = np.load(C + "got/compact.npz", allow_pickle=False)


def table(t, m):
    i = pd.DataFrame([str(s).split("|") for s in Q[t + "_index"]], columns=["name", "value", "p", "rep"]).astype(
        dict(value=float, p=int, rep=int)
    )
    d = pd.DataFrame(Q[f"{t}_{m}"].astype(float), columns=[str(s) for s in Q[t + "_columns"]])
    return pd.concat([i, d], axis=1)


KEY = {
    "PCA": "PCA | standardized, parallel analysis | default",
    "MDS1": "MDS, Manhattan | standardized, 2 | default",
    "tSNE": "t-SNE | standardized, 30 | default",
    "tSNE1": "t-SNE, Manhattan | standardized, 30 | default",
    "UMAP": "UMAP | standardized, 15 | default",
    "UMAP1": "UMAP, Manhattan | standardized, 15 | default",
    "KSE": "Kernel-spectral embedding | standardized, 0.5, eigenvectors 2 to 3 | default",
    "Meta": "Meta-visualization | standardized | default",
}
IN = lambda d: [
    c
    for c in d
    if " | " in str(c) and not str(c).startswith(("Euclidean distance", "Manhattan distance", "t-SNE after removal"))
]  # the settings from which the oracle selects
M = table("M", "near")
V_ = [f for f in (C + "single_features_rivals_100.csv", C + "single_features_rivals_500.csv") if os.path.exists(f)]
ERR = ["Only the variance", "Only the skewness", "Only the tails"]  # two factors affect only this feature
if V_:
    v = pd.concat([pd.read_csv(f) for f in V_])
    v["column"] = v.method + " | " + v.setting + np.where(v.default, " | default", "")
    M = pd.concat([M, v.pivot(index=["name", "value", "p", "rep"], columns="column", values="near").reset_index()], ignore_index=True)
S_ = {}
for f in sys.argv[2:]:
    q = np.load(C + f, allow_pickle=False)
    S_.update({k: q[k] for k in q.files})


def place(prefix, t, net=NET, src=None):
    """long table with one row for each data set, network, and method"""
    S_ = globals()["S_"] if src is None else src
    b = [k[:-2] for k in S_ if k.endswith(f"_{t}/I")][0]
    I = [str(c) for c in S_[b + "/I"]]
    D = None
    for m in [k for k in S_ if k.startswith(b + "/") and k.count("/") == 1 and not k.endswith("/I")]:
        c = [tuple(str(x).split("|")) for x in S_[m + "/c"]]
        w = (
            pd.DataFrame(
                S_[m].astype(float),
                index=pd.MultiIndex.from_tuples([tuple(str(x).split("|")) for x in S_[m + "/i"]], names=I),
                columns=pd.MultiIndex.from_tuples(c, names=["net", "method"]),
            )
            .stack(["net", "method"], future_stack=True)
            .rename(m.split("/")[1])
        )
        D = w.to_frame() if D is None else D.join(w, how="outer")
    D = D.reset_index()
    D["method"] = D["method"].replace(
        {"coordinates": "all axes", "suggested number": "coordinates"}
    )  # the coordinates of the paper have the suggested number of dimensions
    for c in ("value", "n", "p", "rep", "d0"):
        if c in D:
            D[c] = D[c].astype(float) if c == "value" else D[c].astype(float).astype(int)
    return D if net is None else D[D.net == str(net)]


# ---------------------------------------------------------------- 1  recovery of the positions
P = place(PL, "M")
if V_:
    v = pd.read_csv(C + "single_features_place.csv")
    v["method"] = v.method.replace({"coordinates": "all axes", "suggested number": "coordinates"})
    v["net"] = "0"
    P = pd.concat([P, v[[c for c in P if c in v]]], ignore_index=True)
W_ = P.pivot_table(index=["name", "p", "rep"], columns="method", values="near").reset_index()
D = M.merge(W_, on=["name", "p", "rep"])
few = len(D) < len(M)
OUT = {
    "Rotating object",
    "Causal dependence among variables",
    "Heavy-tailed noise",
    "Products of factors",
    "Observation-specific scale",
}  # not covered by the training distribution
OUTSIDE = OUT
COL = [
    KEY["PCA"],
    "coordinates",
    KEY["MDS1"],
    KEY["tSNE"],
    KEY["tSNE1"],
    KEY["UMAP"],
    KEY["UMAP1"],
    KEY["KSE"],
    KEY["Meta"],
    "visualization",
]
for p in (100, 500):
    d = D[D.p == p]
    g = d.drop(columns=["value"]).groupby("name").mean(numeric_only=True)
    s = d.drop(columns=["value"]).groupby("name").sem(numeric_only=True)
    L = IN(g)
    g["oracle"] = g[L].max(axis=1)
    g["who"] = g[L].idxmax(axis=1)
    r = g
    r = r.assign(o=r.coordinates - r[COL].drop(columns=["coordinates", "visualization"]).max(axis=1)).sort_values(
        "o", ascending=False
    )

    def row(n, v):
        return n + " & " + " & ".join(show(v[COL])) + " & %.2f\\\\" % v["oracle"]

    ORDER = list(r.index) if p == 100 else ORDER
    r = r.loc[ORDER]  # the order of p = 100 is used in all tables
    part = (
        lambda t, s: "\\multicolumn{12}{l}{\\emph{%s}}\\\\\n" % t
        + "\n".join(row(n, v) for n, v in s.iterrows())
        + "\n\\addlinespace[1.5pt]\n"
        + row("Average", s.mean(numeric_only=True))
    )
    O[f"mech{p}.rows"] = (
        part("Covered by the training distribution", r[~r.index.isin(OUT) & ~r.index.isin(ERR)])
        + "\n\\addlinespace[3pt]\n"
        + part("Not covered by the training distribution", r[r.index.isin(OUT)])
        + (("\n\\addlinespace[3pt]\n" + part("Factors that affect only one feature other than the mean", r.loc[[x for x in ERR if x in r.index]])) if r.index.isin(ERR).any() else "")
    )
    put(f"mech{p}.se", up(np.nanmax(s[COL].to_numpy())))
    say(f"p = {p}", r[COL + ["two coordinates", "all axes", "oracle", "who"]].round(3))
    say("average", r.mean(numeric_only=True)[COL + ["two coordinates", "all axes", "oracle"]].round(4))
    x = r["coordinates"].round(2)
    y = r[[c for c in COL if c not in ("coordinates", "visualization")]].max(axis=1).round(2)
    put(f"mech{p}.ahead", str(int((x > y).sum())))
    put(f"mech{p}.level", str(int((x == y).sum())))
    put(f"mech{p}.behind", str(int((x < y).sum())))
    e = r["coordinates"].round(2)
    put(f"mech{p}.oracle.ahead", str(int((e >= r.oracle.round(2)).sum())))
    for k_, c_ in zip(("pca", "place", "mds1", "tsne", "tsne1", "umap", "umap1", "kse", "meta", "placev"), COL):
        put(f"mech{p}.avg.{k_}", r[c_].mean(), "%.3f")
    for w_, r_ in (
        ("in", r[~r.index.isin(OUT) & ~r.index.isin(ERR)]),
        ("out", r[r.index.isin(OUT)]),
        *([("err", r[r.index.isin(ERR)])] if r.index.isin(ERR).any() else []),
    ):  # covered by the training distribution or not
        for k_, c_ in (
            ("pca", COL[0]),
            ("place", "coordinates"),
            ("tsne1", COL[4]),
            ("placev", "visualization"),
            ("oracle", "oracle"),
        ):
            put(f"mech{p}.{w_}.{k_}", r_[c_].mean())
        put(f"mech{p}.{w_}.n", str(len(r_)))
    if r.index.isin(ERR).any():  # the three mechanisms in which the factors do not affect the means
        r_ = r[r.index.isin(ERR)]
        put(f"mech{p}.err.min", r_["coordinates"].min())
        put(f"mech{p}.err.max", r_["coordinates"].max())
        put(f"mech{p}.err.other", r_[[c for c in COL if c not in ("coordinates", "visualization")]].max().max())
    put(f"mech{p}.avg.oracle", r["oracle"].mean(), "%.3f")
    put(f"mech{p}.avg.all", r["all axes"].mean(), "%.3f")
    x_ = r[~r.index.isin(ERR)]  # the 18 mechanisms in which the factors affect the means
    for k_, c_ in (("tsne", KEY["tSNE"]), ("umap", KEY["UMAP"]), ("place", "coordinates"), ("pca", KEY["PCA"])):
        put(f"mech{p}.avg18.{k_}", x_[c_].mean(), "%.3f")
    q_ = r[COL].max(axis=1) - r["coordinates"]
    put(f"mech{p}.short", up(q_.max()))
    say("largest distances of the coordinates from the best feasible method", q_.sort_values(ascending=False).head(6).round(4))
    say("largest distance of every method from the best feasible method", (r[COL].max(axis=1).to_numpy()[:, None] - r[COL]).max().round(3))
    n_ = P[(P.p == p) & (P.method == "coordinates")].d.astype(float)
    for k_, v_ in (("median", n_.median()), ("q90", n_.quantile(0.9)), ("max", n_.max())):
        put(f"dim.{k_}.{p}", "%d" % round(v_))
    put(f"mech{p}.avg.best2", max(r[c_].mean() for c_ in COL[2:9]), "%.3f")
    v = r["visualization"].round(2)
    y2 = r[COL[2:9]].max(axis=1).round(2)
    put(f"mech{p}.vis.ahead", str(int((v > y2).sum())))
    put(f"mech{p}.vis.level", str(int((v == y2).sum())))
    dd = d
    q = (dd.coordinates - dd[KEY["PCA"]]).groupby(dd.name)
    e = pd.DataFrame(dict(mean=q.mean(), se=q.sem()))
    say("coordinates minus PCA", e.round(3))
    put(f"mech{p}.pca.gain", e["mean"].mean(), "%.3f")
    put(f"mech{p}.pca.se", np.sqrt((e.se**2).sum()) / len(e), "%.3f")
    q = (dd.visualization - dd[KEY["tSNE1"]]).groupby(dd.name)
    e = pd.DataFrame(dict(mean=q.mean(), se=q.sem()))
    put(f"mech{p}.vis.gain", e["mean"].mean(), "%.3f")
    put(f"mech{p}.vis.se", np.sqrt((e.se**2).sum()) / len(e), "%.3f")
A = D.groupby(["p", "name"]).mean(numeric_only=True).groupby("p").mean()  # all settings, average over the mechanisms


def nice(a):
    m, t = a.split(" | ")[:2]
    v, _, r = t.partition(", ")
    r = r.replace("eigenvectors 2 to ", "2--").replace("parallel analysis", "selected")
    return (
        m.replace("Kernel-spectral embedding", "Kernel-spectral").replace(", Manhattan", " (Manhattan)"),
        (r if v == "standardized" else r + ", raw") or "",
        a.endswith("default"),
    )


L_ = sorted(
    IN(A),
    key=lambda c: (
        nice(c)[0],
        c.split(" | ")[1].split(",")[0] != "standardized",
        [
            float(x) if x.replace(".", "").isdigit() else -1.0
            for x in c.split(" | ")[1].replace(",", "").replace("eigenvectors 2 to ", "").split()[1:]
        ],
    ),
)
cell = lambda a: "%s & %s & %.2f & %.2f" % (
    nice(a)[0],
    nice(a)[1] + ("$^*$" if nice(a)[2] else ""),
    A.loc[100, a],
    A.loc[500, a],
)
half = (len(L_) + 1) // 2
O["settings.rows"] = "\n".join(
    cell(L_[k]) + " & " + (cell(L_[k + half]) if k + half < len(L_) else " & & & ") + "\\\\" for k in range(half)
)
# the same values by method, tuning parameter, and scaling of the variables
TUNING = [
    ("PCA", "PCA", "Number of dimensions"),
    ("MDS (Manhattan)", "MDS (Manhattan)", "Number of dimensions"),
    ("t-SNE", "t-SNE", "Perplexity"),
    ("t-SNE (Manhattan)", "t-SNE (Manhattan)", "Perplexity"),
    ("UMAP", "UMAP", "Number of neighbors"),
    ("UMAP (Manhattan)", "UMAP (Manhattan)", "Number of neighbors"),
    ("Kernel-spectral", "Kernel-spectral embedding", "Bandwidth, eigenvectors"),
    ("Meta-visualization", "Meta-visualization", "None"),
]
rows = []
for method, name, parameter in TUNING:
    G = {}
    for a in (a for a in L_ if nice(a)[0] == method):
        v = nice(a)[1]
        G.setdefault(v.removesuffix(", raw"), {})["raw" if v.endswith(", raw") else "standardized"] = a
    for i, (v, c) in enumerate(G.items()):
        v = v.replace("selected", "Parallel analysis").replace("--", " to ") or "--"
        star = "$^*$" if nice(c["standardized"])[2] else ""
        x = [f"{A.loc[q, c[k]]:.2f}" if k in c else "--" for k in ("standardized", "raw") for q in (100, 500)]
        rows.append(" & ".join([name if i == 0 else "", parameter if i == 0 else "", v + star] + x) + "\\\\")
    if method != TUNING[-1][0]:
        rows[-1] += "\n\\addlinespace[2pt]"
O["tuning.rows"] = "\n".join(rows)
put("settings.n", str(len(L_)))
say("all settings", A[IN(A)].T.round(3))


# ---------------------------------------------------------------- 2  two groups that differ in one feature
F = table("F", "auc")
f = place(PL, "F").pivot_table(index=["name", "value", "p", "rep"], columns="method", values="auc").reset_index()
F = F.merge(f, on=["name", "value", "p", "rep"])
g = F.groupby(["name", "p", "value"]).mean(numeric_only=True).drop(columns="rep")
e = F.groupby(["name", "p", "value"]).sem(numeric_only=True)
g["oracle"] = g[IN(g)].max(axis=1)
K = ["coordinates", "visualization", "all axes"] + list(KEY.values()) + ["oracle"]
say("AUC", g[K].rename(columns={v: k for k, v in KEY.items()}).round(3))
np.savez(
    C + "fig/signals.npz",
    index=np.array(["|".join(map(str, i)) for i in g.index]),
    columns=np.array(K),
    mean=g[K].to_numpy(),
    se=e[[k for k in K if k != "oracle"]].to_numpy(),
)


def size(a, p, v):
    k = np.sqrt(100 * v / p)
    x = dict(
        mean=0.33 * k,
        variance=np.exp(2 * k * np.arctanh(0.24)),
        skewness=0.41 * k,
        dependence=0.17 * np.sqrt(v) * 100 / p,
    )[a]
    return (
        "$\\pm%.2f$" if a == "skewness" else "%.3f" if a == "dependence" and p == 500 else "%.2f"
    ) % x  # size of the difference in every variable


put("sig.se", up(np.nanmax(e[COL].to_numpy())))
for a in ("mean", "variance", "skewness", "dependence"):
    for p in (100, 500):
        for v in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            for k, c in {**KEY, "PLACE": "coordinates", "PLACEv": "visualization"}.items():
                put(f"sig.{a}.{p}.{v:g}.{k}", g.loc[(a, p, v), c])


first = pd.DataFrame(
    {
        k: {
            (a, p): next((v for v in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if g.loc[(a, p, v), c] >= 0.9), np.inf)
            for a in ("mean", "variance", "skewness", "dependence")
            for p in (100, 500)
        }
        for k, c in {**KEY, "PLACE": "coordinates", "PLACEv": "visualization"}.items()
    }
)
say("smallest strength with an average AUC of at least 0.9", first)
put("sig.var.other", max(g.loc[("variance", 100, 1.0), c] for c in COL if c not in ("coordinates", "visualization")))
put("sig.skew.other", max(g.loc[("skewness", 100, 1.0), c] for c in COL if c not in ("coordinates", "visualization")))
for p in (100, 500):
    for k in ("PLACE", "MDS1"):
        O[f"sig.need.{p}.{k}"] = (
            size("variance", p, first.loc[("variance", p), k]) if ("variance", p) in first.index else "??"
        )
L2 = []
for a in ("mean", "variance", "skewness", "dependence"):  # all methods, for the supplement
    for p in (100, 500):
        for v in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            q = g.loc[(a, p, v)]
            m_ = max(round(q[c], 2) for c in COL)
            L2.append(
                (a.capitalize() if (p, v) == (100, 0.25) else "")
                + " & "
                + (str(p) if v == 0.25 else "")
                + " & "
                + size(a, p, v)
                + " & "
                + " & ".join(show(q[COL]))
                + "\\\\"
            )
        L2.append("\\addlinespace[2pt]" if p == 100 else ("\\midrule" if a != "dependence" else ""))
O["sigall.rows"] = "\n".join(x for x in L2 if x)


# ---------------------------------------------------------------- 3  noise with heavy tails
H = table("H", "near").merge(
    place(PL, "H")
    .replace(dict(value={np.inf: 999.0}))
    .pivot_table(index=["name", "value", "p", "rep"], columns="method", values="near")
    .reset_index(),
    on=["name", "value", "p", "rep"],
)
g = H.groupby("value").mean(numeric_only=True).drop(columns=["p", "rep"])
e = H.groupby("value").sem(numeric_only=True)
g["oracle"] = g[IN(g)].max(axis=1)
say("heavy tails", g[K].rename(columns={v: k for k, v in KEY.items()}).round(3))
np.savez(
    C + "fig/tails.npz",
    value=g.index.to_numpy(),
    columns=np.array(K),
    mean=g[K].to_numpy(),
    se=e[[k for k in K if k != "oracle"]].to_numpy(),
)
put("tail.se", np.nanmax(e[[k for k in K if k != "oracle"]].to_numpy()))
for v, a in ((1.0, "1"), (1.5, "15"), (2.0, "2"), (3.0, "3"), (5.0, "5"), (999.0, "inf")):
    for k, c in {**KEY, "PLACE": "coordinates", "PLACEv": "visualization"}.items():
        put(f"tail.{a}.{k}", g.loc[v, c])


# ---------------------------------------------------------------- 4  computed variables
c = table("C", "same").merge(
    place(PL, "C").pivot_table(index=["name", "rep"], columns="method", values="same").reset_index(), on=["name", "rep"]
)
g = c.groupby("name").mean(numeric_only=True).drop(columns=["p", "rep", "value"])
e = c.groupby("name").sem(numeric_only=True)
N = {
    "a": "(a) No additional variables",
    "b": "(b) $100$ ratios",
    "c": "(c) $100$ weighted sums",
    "d": "(d) Strong signal",
    "e": "(e) Strong signal, $100$ copies",
}
R = (
    [KEY["PCA"], KEY["MDS1"], KEY["tSNE"], KEY["UMAP"]]
    + [f"t-SNE after removal | standardized, {q}" for q in (0.9, 0.7, 0.5)]
    + ["coordinates", "visualization"]
)
O["comp.rows"] = "\n".join(N[k] + " & " + " & ".join(show(v[R])) + "\\\\" for k, v in g.iterrows())
R6 = [m for m in R if "removal" not in m]  # the table of the paper does not contain the removal of correlated variables
O["comp.cut"] = "\n".join(N[k] + " & " + " & ".join(show(v[R6])) + "\\\\" for k, v in g.iterrows())
put("comp.se", up(np.nanmax(e[R].to_numpy())))
say("computed variables", g[R + [KEY["tSNE1"], KEY["UMAP1"], KEY["KSE"], KEY["Meta"], "all axes"]].round(3))
for k in "abcde":
    for a, b in dict(
        PCA=KEY["PCA"],
        tSNE=KEY["tSNE"],
        UMAP=KEY["UMAP"],
        MDS1=KEY["MDS1"],
        PLACE="coordinates",
        PLACEv="visualization",
    ).items():
        put(f"comp.{k}.{a}", g.loc[k, b])


# ---------------------------------------------------------------- 5  accuracy of the network
t = pd.read_csv(C + "calibration.csv")
g = t.groupby(["n", "p"]).mean(numeric_only=True)
say("reported and recovered", g[["recovered", "true", "share", "errors"]].round(3))
for (n, p), v in g.iterrows():
    put(f"cal.{n}.{p}.rep", v.recovered)
    put(f"cal.{n}.{p}.rec", v.true)
put("cal.single", (t.recovered - t.true).abs().mean())
put("cal.max", up((g.recovered - g.true).abs().max()))
put("cal.corr", np.corrcoef(t.recovered, t.true)[0, 1])
put("cal.shares", t.share.mean(), "%.3f")
put("cal.errors", t.errors.mean())
put("cal.n", str(len(t)))


# ---------------------------------------------------------------- 6  further studies
MORE = (
    pd.concat([pd.read_csv(C + f"suggest_more_{i}.csv") for i in (0, 1)])
    if all(os.path.exists(C + f"suggest_more_{i}.done") for i in (0, 1))
    else None
)


def more(t):
    """results of the further studies; the coordinates of PLACE have the suggested number of dimensions"""
    if not any(k.endswith(f"_{t}/I") for k in S_):
        return None
    v = place(MO, t)
    if MORE is None or t not in "PNSGK":
        return v
    c = MORE[MORE.task == t].dropna(axis=1, how="all")
    o = v[v.method == "PLACE, coordinates"]
    a = c[c.method == "all axes"]
    num = [x for x in a if x in o and x not in ("task", "key", "rep", "method", "d")]
    say(
        f"study {t}, all axes and suggested number",
        pd.DataFrame(
            {
                "kept before": o[num].mean(),
                "all axes": a[num].mean(),
                "suggested number": c[c.method == "suggested number"][num].mean(),
            }
        ).round(4),
    )
    return pd.concat(
        [v[v.method != "PLACE, coordinates"], c[c.method == "suggested number"].assign(method="PLACE, coordinates")]
    )


riv = lambda t: pd.read_csv(C + f"got/res/more_{t}.csv")
v = more("P")
if v is not None:
    g = pd.concat([riv("P"), v]).groupby("method")[["between", "spread", "again"]]
    m, e = g.mean(), g.sem()
    say("eight groups", m.round(3))
    put(
        "prac.se",
        up(
            e.loc[
                [
                    "PCA, two axes",
                    "PCA",
                    "MDS, Manhattan",
                    "t-SNE",
                    "UMAP",
                    "PLACE, visualization",
                    "PLACE, coordinates",
                ],
                ["between", "spread"],
            ]
            .max()
            .max()
        ),
    )
    X = ["PCA, two axes", "PCA", "MDS, Manhattan", "t-SNE", "UMAP", "PLACE, visualization", "PLACE, coordinates"]
    O["prac.rows"] = "\n".join(
        a + " & " + " & ".join(two(m.loc[x, b]) for x in X) + "\\\\"
        for a, b in (
            ("Distances between groups", "between"),
            ("Spreads of the groups", "spread"),
            ("After a negligible change", "again"),
        )
    )
    for a, b in dict(
        pca2="PCA, two axes",
        pca="PCA",
        mds="MDS, Manhattan",
        tsne="t-SNE",
        umap="UMAP",
        map="PLACE, visualization",
        pos="PLACE, coordinates",
    ).items():
        put("prac.bet." + a, m.loc[b, "between"])
        put("prac.size." + a, m.loc[b, "spread"])
        put("prac.again." + a, m.loc[b, "again"])
v = more("N")
if v is not None:
    g = pd.concat([riv("N"), v]).groupby("method").silhouette.mean()
    say("independent noise", g.round(3))
    put("noise.recovered", v.recovered.mean())
    put("noise.max", up(v.recovered.max()))
    for a, b in dict(
        pca2="PCA, two axes",
        tsne="t-SNE",
        umap="UMAP",
        mds="MDS, Manhattan",
        ref="normal sample",
        map="PLACE, visualization",
        pos="PLACE, coordinates",
    ).items():
        put("noise.sil." + a, g[b])
v = more("S")
if v is not None:
    d = pd.concat([riv("S"), v])
    m = d.groupby(["method", "key"])[["distances", "location"]].mean()
    e = d.groupby(["method", "key"])[["distances", "location"]].sem()
    say("path, branches, square", m.unstack().round(3))
    put("cont.se", up(e.max().max()))
    X = ["PCA, two axes", "PCA", "MDS, Manhattan", "t-SNE", "UMAP", "PLACE, visualization", "PLACE, coordinates"]
    KS = ["(0, 0)", "(1, 0)", "(2, 0)", "(0, 1)", "(1, 1)", "(2, 1)"]

    def both(x, k):
        """rank correlation of the distances, and in parentheses the accuracy of the location"""
        b = max(round(m.loc[(y, k), "distances"], 2) for y in X)
        v = m.loc[(x, k)]
        return show([v.distances], b)[0] + ("" if np.isnan(v.location) else " (%.2f)" % v.location)

    O["cont.rows"] = "\n".join(x + " & " + " & ".join(both(x, k) for k in KS) + "\\\\" for x in X)
v = more("G")
if v is not None:
    d = pd.concat([riv("G"), v])
    m = d.groupby(["method", "key"])[["order", "distances"]].agg(["mean", "sum"])
    say("group in the center", m.round(3))
    X = [
        "PCA, two axes",
        "PCA",
        "PCA, five axes",
        "MDS, Manhattan",
        "t-SNE",
        "UMAP",
        "PLACE, visualization",
        "PLACE, coordinates",
    ]
    B = {
        (k, c): max((m.loc[(x, k), (c, a)] for x in X))
        for k in ("(0,)", "(1,)")
        for c, a in (("order", "sum"), ("distances", "mean"))
    }
    f_ = lambda x, k, c: (
        "\\textbf{%s}"
        if (
            m.loc[(x, k), ("order", "sum")] == B[k, "order"]
            if c == "order"
            else round(m.loc[(x, k), ("distances", "mean")], 2) == round(B[k, "distances"], 2)
        )
        else "%s"
    ) % ("%d" % m.loc[(x, k), ("order", "sum")] if c == "order" else "%.2f" % m.loc[(x, k), ("distances", "mean")])
    O["center.rows"] = "\n".join(
        x
        + " & "
        + f_(x, "(0,)", "order")
        + " & "
        + f_(x, "(0,)", "distances")
        + " & "
        + f_(x, "(1,)", "distances")
        + "\\\\"
        for x in X
    )  # the order of the true distances is not always the intended one in the nonlinear setting, so it is not reported there
v = more("K")
if v is not None:
    g = pd.concat([riv("K"), v]).groupby("method").same.mean()
    say("copies with errors", g.round(3))
    for a, b in {
        "place": "PLACE, coordinates",
        "map": "PLACE, visualization",
        "tsne": "t-SNE",
        "pca": "PCA",
        "tsne9": "t-SNE, threshold 0.9",
    }.items():
        put("copies." + a, g[b])
# ---------------------------------------------------------------- the values of the methods in the main tables for every data set, for table_twelve_methods.py
back = {v: k for k, v in KEY.items()}
for t_, x_, i_ in (
    ("M", D, ["name", "p", "rep"]),
    ("F", F, ["name", "value", "p", "rep"]),
    ("H", H, ["name", "value", "p", "rep"]),
    ("C", c, ["name", "rep"]),
):
    x_[i_ + COL].rename(columns=back).to_csv(C + f"exam_{t_}.csv", index=False)

os.makedirs(W + "/results", exist_ok=True)
open(W + "/results/results.tex", "w").write(
    "% written by table_simulation.py from the exam files; do not edit by hand\n"
    + "\n".join("\\defres{%s}{%s}" % kv for kv in O.items())
    .replace("PLACE, visualization &", "PLACE (visual) &")
    .replace("PLACE, coordinates &", "PLACE (coordinates) &")
    + "\n"
)
open(W + "/results/summary.txt", "w").write("\n\n".join(info))
print("\n\n".join(info)[: int(os.environ.get("SHOW", 200000))])
