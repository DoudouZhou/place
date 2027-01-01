"""Twenty further public data sets of Sections 5.1 and 5.3, in addition to those of outcomes.py.

    python -I further_data_sets.py OUT.csv PART PARTS

Stability: proportion of the ten nearest neighbors that are kept when as many computed variables are added as the data set contains.
Prediction: the outcome, which was removed from the data, is predicted from 2, 5, and 10 coordinates and from all variables by a linear model and by a random forest, five-fold cross-validation, repeated five times.
DATA.md gives the sources; the files are read from PLACE_DIR/.cache/further_data."""

import gzip, io, os, sys, types, warnings

warnings.filterwarnings("ignore")
ARGS, sys.argv = sys.argv[1:], sys.argv[:1]
W = os.environ["PLACE_DIR"]
NET = os.environ.get("NET", W + "/.cache/got/place.npz")
D = types.ModuleType("real_data")
D.__file__ = W + "/real_data.py"
sys.modules["real_data"] = D
exec(compile(open(D.__file__).read(), "real_data.py", "exec"), D.__dict__)
import umap, numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

E = D.E
FOLDER = W + "/.cache/further_data/"
SETS = [  # source, outcome, categorical, variables that are removed
    ("HistData/Guerry", "Region", True, "dept Department MainCity"),
    ("Ecdat/University", "resgr", False, ""),
    ("folio/kommos", "type", True, "date"),
    ("cluster/votes.repub", "X1976", False, ""),
    ("heplots/MockJury", "Crime", True, "Attr"),
    ("bayesrules/basketball", "height", False, "player_name year team starter"),
    ("Sonar", "class", True, ""),
    ("fpp2/visnights", "NSWMetro", False, ""),
    ("agridat/vargas.wheat1.traits", "gen", True, "rep year"),
    ("medicaldata/smartpill", "Age", False, "Race Group Gender"),
    ("Ecdat/HC", "depvar", True, ""),
    ("fivethirtyeight/fandango", "imdb", False, "film imdb_norm imdb_norm_round imdb_user_vote_count"),
    ("archdata/Bornholm", "Period", True, "Number Site"),
    ("DAAG/bomregions2021", "SOI", False, "Year"),
    ("asaur/hepatoCellular", "Cirrhosis", True, "Number TNM BCLC OS Death RFS Recurrence"),
    ("KMsurv/bmt", "z1", False, "group"),
    ("Libras", "class", True, ""),
    ("Ecdat/OCC1950", "2016", False, ""),
    (
        "bayesrules/weather_australia",
        "location",
        True,
        "windgustdir winddir9am winddir3pm raintoday raintomorrow risk_mm",
    ),
    ("medicaldata/blood_storage", "Age", False, "Censor Recurrence TimeToRecurrence"),
]


def prepare(i):
    """name, whether the outcome is categorical, variables, outcome"""
    source, target, categorical, drop = SETS[i]
    name = source.split("/")[-1]
    if name == "Libras":  # Penn Machine Learning Benchmarks
        x = pd.read_csv(io.BytesIO(gzip.decompress(open(FOLDER + "Libras.tsv.gz", "rb").read())), sep="\t")
        x.columns = ["x%d" % (j + 1) for j in range(x.shape[1] - 1)] + [target]
    elif name == "Sonar":
        x = pd.read_csv(FOLDER + "Sonar.csv", header=None)
        x.columns = ["x%d" % (j + 1) for j in range(x.shape[1] - 1)] + [target]
    else:  # Rdatasets
        x = pd.read_csv(FOLDER + name + ".csv", index_col=0)
    x = x.drop(columns=drop.split()).dropna(subset=[target])
    if name == "Bornholm":
        x[target] = x[target].str[0]
    x = x.drop_duplicates()
    if categorical:
        x = x.loc[x.groupby(target)[target].transform("size") >= 8]
    y = x.pop(target)
    x = x.fillna(x.median())
    x = x.loc[:, x.nunique() > 1]
    return name, categorical, x.to_numpy(float), y.astype(str if categorical else float).to_numpy()


def add_computed(X, m, seed):
    """adds m variables that are computed from three variables with more than ten different values"""
    r = np.random.default_rng(seed)
    Z = E.z01(X)
    u = np.array([len(np.unique(c)) for c in X.T])
    o = np.flatnonzero(u > 10)
    o = o if len(o) >= 3 else np.argsort(-u)[:3]
    B = np.clip(Z[:, r.choice(o, 3, replace=False)], -5, 5)
    Q = []
    for _ in range(m):
        if r.random() < 0.5:
            i, j = r.choice(3, 2, replace=False)
            Q.append((B[:, i] + 6) / (B[:, j] + 6))
        else:
            Q.append(B @ r.normal(size=3))
    return np.c_[X, np.array(Q).T]


def defaults(X):
    """the output of every method with its default settings"""
    X = X[:, X.std(0) > 1e-12]
    Z = E.z01(X)
    P, s = E.pcs(Z)
    c = P[:, :50]
    D1 = cdist(Z, Z, "cityblock")
    Q = E.mds(D1)
    a = dict(perplexity=min(30, (len(X) - 1) / 3), random_state=0)
    r = D.fit(X, NET)
    O = {
        "PLACE": r.coordinates(),
        "PLACE, visualization": r.visualization(),
        "PCA": P[:, : E.parallel(X, s, np.random.default_rng(1))],
        "MDS": Q[:, :2],
        "t-SNE": TSNE(2, init="pca", **a).fit_transform(c),
        "t-SNE, Manhattan": TSNE(2, metric="precomputed", init=Q[:, :2] / Q[:, 0].std() * 1e-4, **a).fit_transform(D1),
        "UMAP": umap.UMAP(random_state=0, n_jobs=1).fit_transform(c),
        "UMAP, Manhattan": umap.UMAP(random_state=0, metric="manhattan", n_jobs=1).fit_transform(Z),
        "KSE": E.kse(Z, 0.5)[:, 1:3],
        "Meta": E.meta(Z),
    }
    return {k: np.asarray(v, float) for k, v in O.items()}, r


def near(Y, k=10):
    A = cdist(Y, Y)
    np.fill_diagonal(A, np.inf)
    return np.argpartition(A, k, 1)[:, :k]


def predict(Y, y, categorical, repetitions=5):
    """accuracy of the linear model and of the random forest: proportion of the variance that is explained, or proportion of correct predictions averaged over the classes"""
    out = []
    for forest in (False, True):
        v = []
        for b in range(repetitions):
            folds = (StratifiedKFold if categorical else KFold)(5, shuffle=True, random_state=b)
            p = np.empty(len(y), dtype=object if categorical else float)
            for train, test in folds.split(Y, y if categorical else None):
                if forest:
                    m = (RandomForestClassifier if categorical else RandomForestRegressor)(
                        200, min_samples_leaf=3, max_features="sqrt" if categorical else 1 / 3.0, random_state=0
                    )
                else:
                    m = make_pipeline(
                        StandardScaler(), LogisticRegression(max_iter=2000) if categorical else LinearRegression()
                    )
                p[test] = m.fit(Y[train], y[train]).predict(Y[test])
            if categorical:
                v.append(balanced_accuracy_score(list(y), list(p)))
            else:
                v.append(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        out.append(float(np.mean(v)))
    return out


NAME = {"MDS, Manhattan": "MDS", "Kernel-spectral embedding": "KSE"}

if __name__ == "__main__":
    out, part, parts = ARGS[0], int(ARGS[1]), int(ARGS[2])
    R = []
    for i in range(part, len(SETS), parts):
        name, categorical, X, y = prepare(i)
        n, p = X.shape
        base = dict(name=name, n=n, p=p, categorical=categorical)
        before, r = defaults(X)
        after, _ = defaults(add_computed(X, p, 243000 + i))
        for m in before:
            kept = np.mean([len(np.intersect1d(a, b)) / 10 for a, b in zip(near(before[m]), near(after[m]))])
            R.append(dict(base, measure="stability", method=m, recovered=r.recovered if m == "PLACE" else None, value=kept))
        C = {(NAME.get(m, m), d): Y for (m, v, d), Y in D.outputs(X).items() if v == "standardized"}
        C.update({("PLACE", d): r.coordinates(d) for d in (2, 5, 10)})
        C[("No reduction", p)] = E.z01(X)
        for (m, d), Y in C.items():
            for model, v in zip(("linear", "forest"), predict(np.asarray(Y, float), y, categorical)):
                R.append(dict(base, measure="prediction", method=m, d=d, model=model, value=v))
        pd.DataFrame(R).to_csv(out, index=False)
        print(i, name, n, p, flush=True)
