"""Prediction of outcomes that were removed from the data: second group of data sets, Section 5.3.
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
T2 = mod("outcome_data", W + "/.cache/outcome_data.py")
tables = T2.tables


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
