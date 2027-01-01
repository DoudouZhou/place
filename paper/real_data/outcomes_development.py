"""Prediction of outcomes that were removed from the data: first group of data sets, used during the development of the method.
tables reads the data sets, clean prepares them, and use gives the accuracy of a linear model and of a random forest, five-fold cross-validation, five times with the same folds for all methods.  Loaded by real_data.py.
"""

import os, sys

os.environ.update({k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")})
W = os.environ["PLACE_DIR"]
C = W + "/.cache/"
A = sys.argv[1:]
sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(os.environ["PLACE_DIR"])]
import warnings

warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, pickle, time, importlib.util, types


def mod(name, path, sub=None):
    s = open(path).read()
    for a, b in sub or []:
        assert a in s
        s = s.replace(a, b)
    m = types.ModuleType(name)
    m.__file__ = path
    sys.modules[name] = m
    exec(compile(s, path, "exec"), m.__dict__)
    return m


R = lambda a, b: pd.read_csv(C + f"down/{a}_{b}.csv", low_memory=False).drop(columns="rownames")


def tables():
    d = R("modeldata", "meats")
    y = d[["fat", "protein"]]
    yield "meat spectra", d.drop(columns=["water", "fat", "protein"]), y
    d = R("modeldata", "chem_proc_yield")
    yield "chemical process", d.drop(columns="yield"), d[["yield"]]
    d = R("modeldata", "permeability_qsar")
    yield "molecules, permeability", d.drop(columns="permeability"), np.log(d[["permeability"]])
    d = R("modeldata", "ad_data")
    x = d.drop(columns=["tau", "p_tau", "Ab_42", "Genotype", "Class"])
    yield "blood proteins", x, d[["tau", "Ab_42"]]
    yield "blood proteins (class)", x, d["Class"]
    d = R("MedDataSets", "bdims_tbl_df")
    yield "body measurements", d.drop(columns=["age", "wgt", "hgt", "sex"]), d[["wgt", "hgt", "age"]]
    m = pd.read_csv(C + "down/agridat_hadasch.lettuce.markers.csv").drop(columns="rownames").set_index("gen")
    g = pd.read_csv(C + "down/agridat_hadasch.lettuce.csv")
    y = (g.dmr - g.groupby("loc").dmr.transform("mean")).groupby(g.gen).mean().rename("dmr").reindex(m.index)
    yield "lettuce markers", m.reset_index(drop=True), y.reset_index(drop=True).to_frame()
    d = R("causaldata", "nhefs_complete")
    late = [c for c in d if c.endswith("82") or "82_" in c or c.endswith("_82")]
    yield "health survey", d.drop(
        columns=["seqn", "death", "yrdth", "modth", "dadth", "sbp", "dbp", "id", "censored", "older"]
        + [c for c in late if c in d]
    ), d[["sbp"]]
    d = R("CardioDataSets", "mriCardioVars_tbl_df")
    x = d.drop(columns=["ptid", "mridate", "dsst", "fev", "obstime", "death", "race"])
    x["sex"] = (x.sex == "Male").astype(float)
    yield "elderly, heart and brain", x, d[["dsst", "fev"]]
    d = R("modeldata", "Chicago")
    yield "train stations", d.drop(columns=["ridership", "date"]), d[["ridership"]]
    d = R("dslabs", "tissue_gene_expression")
    yield "tissues (class)", d.drop(columns="y"), d["y"]
    d = R("modeldata", "leaf_id_flavia")
    yield "leaves (class)", d.select_dtypes("number"), d["species"]
    d = R("modeldata", "cells")
    yield "cell images (class)", d.drop(columns=["case", "class"]), d["class"]
    d = R("modeldata", "pd_speech")
    yield "voice, Parkinson (class)", d.drop(columns="class"), d["class"]
    d = R("modeldata", "hepatic_injury_qsar")
    yield "molecules, liver injury (class)", d.drop(columns="class"), d["class"]


def clean(X, Y):
    X = X.astype(float).reset_index(drop=True)
    Y = (Y if isinstance(Y, pd.DataFrame) else Y.to_frame("class")).reset_index(drop=True)
    k = (~X.duplicated()) & Y.notna().all(axis=1)
    X, Y = X[k], Y[k]
    i = np.random.default_rng(0).permutation(len(X))[:600]
    X, Y = X.iloc[i], Y.iloc[i]
    if "class" in Y:
        u = Y["class"].value_counts()
        k = Y["class"].isin(u[u >= 8].index)
        X, Y = X[k], Y[k]
    X = X.fillna(X.median()).to_numpy()
    return X[:, X.std(0) > 1e-9 * (1 + np.abs(X.mean(0)))], Y.reset_index(drop=True)


from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV, LogisticRegressionCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score


def use(Z, y, cls, full=False, reps=5):
    """share of the outcome's variation predicted (R2), or balanced accuracy: linear, random forest"""
    out = []
    for kind in ("linear", "forest"):
        v = []
        for rep in range(reps if not (full and kind == "forest") else 2):
            kf = (StratifiedKFold if cls else KFold)(5, shuffle=True, random_state=rep)
            p = np.empty(len(y), dtype=object if cls else float)
            for a, b in kf.split(Z, y if cls else None):
                if kind == "forest":
                    m = (RandomForestClassifier if cls else RandomForestRegressor)(
                        200, min_samples_leaf=3, max_features="sqrt" if (cls or full) else 1 / 3.0, random_state=0
                    )
                elif cls:
                    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.01 if full else 1.0, max_iter=2000))
                else:
                    m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-3, 5, 17)) if full else LinearRegression())
                p[b] = m.fit(Z[a], y[a]).predict(Z[b])
            v.append(
                balanced_accuracy_score(list(y), list(p))
                if cls
                else 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
            )
        out.append(float(np.mean(v)))
    return out
