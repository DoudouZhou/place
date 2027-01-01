"""Data sets of the second group and their outcomes (Sections 5.1 and 5.3).
Rules, the same for all data sets:  outcome as listed;  variables that contain the outcome in another form, names and numbers of the objects are left out (listed);
numbers stay as they are;  variables with two values become 0/1;  text variables with 3 to 12 values become one 0/1 variable for each value;  text with more values is left out;  missing numbers are filled with the median;
at most 600 observations, drawn at random with a fixed seed;  a class needs at least 8 observations."""

import numpy as np, pandas as pd, os

C = os.environ["PLACE_DIR"] + "/.cache/down/"
L = [
    ("baseball salaries", "ISLR_Hitters", "log Salary", []),
    ("house prices", "modeldata_ames", "log Sale_Price", []),
    ("baseball players", "wooldridge_mlb1", "lsalary", ["salary"]),
    ("basketball wages", "wooldridge_nbasal", "lwage", ["wage"]),
    ("wages", "wooldridge_wage1", "lwage", ["wage"]),
    ("law schools", "wooldridge_lawsch85", "lsalary", ["salary"]),
    ("sleep", "wooldridge_sleep75", "sleep", ["slpnaps", "leis1", "leis2", "leis3"]),
    ("cars, 1993", "MASS_Cars93", "log Price", ["Min.Price", "Max.Price", "Manufacturer", "Model", "Make"]),
    (
        "cars, 2021",
        "openintro_epa2021",
        "comb_mpg",
        ["city_mpg", "hwy_mpg", "guzzler", "model_type_index", "carline", "mfr_code"],
    ),
    ("course evaluations", "openintro_evals", "score", ["course_id", "prof_id"]),
    (
        "songs",
        "bayesrules_spotify",
        "popularity",
        ["track_id", "title", "artist", "album_id", "album_name", "album_release_date", "playlist_name", "playlist_id"],
    ),
    ("counties", "ggplot2_midwest", "percollege", ["percprof", "PID", "county"]),
    (
        "homes near a trail",
        "Stat2Data_RailsTrails",
        "Price2014",
        [
            "Adj1998",
            "Adj2007",
            "Adj2011",
            "Diff2014",
            "PctChange",
            "Price1998",
            "Price2007",
            "Price2011",
            "HouseNum",
            "StreetNum",
            "StreetName",
            "Zip",
        ],
    ),
    ("addiction, mood", "mosaicData_HELPrct", "cesd", ["id"]),
    ("liver disease", "survival_pbc", "log bili", ["id", "time", "status"]),
    ("mental tests, age", "sem_HS.data", "age", ["id", "school", "grade", "agey", "agem"]),
    ("mental tests, school (class)", "sem_HS.data", "class school", ["id", "grade", "agey", "agem"]),
    ("personality items (class)", "psych_bfi", "class gender", ["education", "age"]),
    ("loan decisions (class)", "wooldridge_loanapp", "class approve", ["action", "reject"]),
    ("staff leaving (class)", "modeldata_attrition", "class Attrition", []),
    ("animal traces (class)", "modeldata_scat", "class Species", ["Year"]),
    ("stroke (class)", "modeldata_ischemic_stroke", "class stroke", []),
    ("customers A (class)", "modeldata_wa_churn", "class churn", []),
    ("customers B (class)", "modeldata_mlc_churn", "class churn", []),
    ("intensive care (class)", "vcdExtra_ICU", "class died", []),
    ("news (class)", "bayesrules_fake_news", "class type", ["title", "text", "url", "authors"]),
    ("emails (class)", "openintro_email", "class spam", ["time"]),
]


def coded(d):
    O = {}
    for c in d:
        v = d[c]
        if v.dtype.kind in "biuf":
            O[c] = v.astype(float)
            continue
        w = pd.to_numeric(v, errors="coerce")
        if v.notna().any() and w.notna().sum() == v.notna().sum():
            O[c] = w
            continue
        u = sorted(v.dropna().astype(str).unique())
        if len(u) == 2:
            O[c] = (v.astype(str) == u[1]).astype(float).where(v.notna())
        elif 3 <= len(u) <= 12:
            for a in u:
                O[f"{c}={a}"] = (v.astype(str) == a).astype(float)
    return pd.DataFrame(O)


def tables():
    for name, f, out, drop in L:
        d = pd.read_csv(C + f + ".csv", low_memory=False).drop(columns="rownames", errors="ignore")
        if out == "age":
            y = (d.agey + d.agem / 12).rename("age")
            used = []
        else:
            k = out.split()[-1]
            y = d[k]
            used = [k]
        if out.startswith("log "):
            y = np.log(pd.to_numeric(y, errors="coerce"))
        x = coded(d.drop(columns=[c for c in drop + used if c in d]))
        yield name, x, (
            (y if out.startswith("class") else y.rename("y").astype(float).to_frame())
            if not out.startswith("class")
            else y.rename("class").astype(str).where(y.notna())
        )


if __name__ == "__main__":
    for n, x, y in tables():
        print(
            n.ljust(32),
            x.shape,
            "outcome",
            getattr(y, "name", None) or list(y),
            "missing",
            round(float(x.isna().mean().mean()), 3),
        )
