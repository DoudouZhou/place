"""How much the output changes when computed variables are added to real data.   python stability_real.py OUT.csv PART PARTS M [LIST]
For the data sets of Section 5.1: proportion of the ten nearest neighbors of each observation in the output that are still among the ten nearest neighbors after M variables have been added that are computed from three of the variables.  M = p: as many variables as the data set has.  KEEP=1 also stores the two-dimensional outputs, which Figure 3 shows for the baseball players.
"""

import os, sys, time

W = os.environ["PLACE_DIR"]
A = sys.argv[1:]
sys.argv = ["real_computed.py"]
src = open(W + "/real_computed.py").read().split('\nif __name__ == "__main__":')[0].replace("A = sys.argv[1:]\n", "")
exec(compile(src, W + "/real_computed.py", "exec"))


def near(Y, k=10):
    D = cdist(Y, Y)
    np.fill_diagonal(D, np.inf)
    return np.argpartition(D, k, 1)[:, :k]


def every(X):
    X = X[:, X.std(0) > 1e-12]
    Z = E.z01(X)
    P, sv = E.pcs(Z)
    C = P[:, :50]
    pa = E.parallel(X, sv, np.random.default_rng(1))
    D1 = cdist(Z, Z, "cityblock")
    Q = E.mds(D1)
    n = len(X)
    per = min(30, (n - 1) / 3)
    r = g["fit"](X, NET)
    F = r.position(n)
    return {
        "PCA": P[:, :pa],
        "MDS": Q[:, :2],
        "t-SNE": TSNE(2, perplexity=per, random_state=0, init="pca").fit_transform(C),
        "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(C),
        "KSE": E.kse(Z, 0.5)[:, 1:3],
        "t-SNE, Manhattan": TSNE(
            2, perplexity=per, metric="precomputed", init=Q[:, :2] / Q[:, 0].std() * 1e-4, random_state=0
        ).fit_transform(D1),
        "UMAP, Manhattan": umap.UMAP(random_state=0, metric="manhattan", n_jobs=1).fit_transform(Z),
        "Meta": E.meta(Z),
        "PLACE, coordinates": F[:, np.abs(F).max(0) > 1e-9],
        "PLACE, visualization": r.map(),
    }, r


out, part, parts, M_ = A[0], int(A[1]), int(A[2]), A[3]
L = [int(a) for a in A[4].split(",")] if len(A) > 4 else list(range(g["COUNT"]["Q"]))
R = []
for i in L[part::parts]:
    t = time.time()
    X, y, name, _ = g["data"]("Q", i)
    m = X.shape[1] if M_ == "p" else int(M_)
    O, r0 = every(X)
    V, r1 = every(add(X, m, np.random.default_rng([61, i, m])))
    a = {
        q: float(
            np.mean(
                [
                    len(np.intersect1d(u, v)) / 10
                    for u, v in zip(near(np.asarray(O[q], float)), near(np.asarray(V[q], float)))
                ]
            )
        )
        for q in O
    }
    R += [
        dict(
            i=i,
            name=name,
            n=len(X),
            p=X.shape[1],
            added=m,
            method=q,
            kept=v,
            recovered=r0.recovered,
            recovered_added=r1.recovered,
        )
        for q, v in a.items()
    ]
    pd.DataFrame(R).to_csv(W + "/.cache/" + out, index=False)
    print(
        i,
        name,
        X.shape,
        {q: round(v, 2) for q, v in a.items()},
        round(r0.recovered, 2),
        round(r1.recovered, 2),
        "%.0f s" % (time.time() - t),
        flush=True,
    )
    if os.environ.get("KEEP"):
        np.savez_compressed(
            W + "/.cache/stable_" + name.replace(" ", "_") + ("" if M_ == "p" else "_" + M_) + ".npz",
            y=np.asarray(y.iloc[:, 0].astype(str)),
            **{f"{q}|{c}": np.asarray(v, float)[:, :2] for c, z in (("before", O), ("after", V)) for q, v in z.items()},
        )
