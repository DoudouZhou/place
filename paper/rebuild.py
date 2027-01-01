"""Rebuilds the tables, the numbers in the text, and the figures of the paper from the stored results.   python rebuild.py [OUT]
A new folder OUT (default: rebuilt) gets the programs and the results in the layout that the programs expect. Then the programs of `tables` write
OUT/results/*.tex, which are compared with results/tex, and draw_final.py writes OUT/paper_figures. No data set has to be downloaded and nothing is fitted again.
Requires numpy, pandas, scipy, scikit-learn, matplotlib, and numba."""

import os, sys, glob, shutil, subprocess, numpy as np, pandas as pd

H = os.path.dirname(os.path.abspath(__file__))
W = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "rebuilt")
C = W + "/.cache/"
R = H + "/results/"
if os.path.exists(W):
    sys.exit(W + " exists; choose a new folder")
for d in ("results", ".cache/got/res", ".cache/sd", ".cache/real_data", ".cache/fig", "place"):
    os.makedirs(os.path.join(W, d))
for f in glob.glob(H + "/*/*.py"):
    d = os.path.basename(os.path.dirname(f))
    if d == "figure_s4":
        continue
    shutil.copy(f, C + "fig/" if d == "figures" else C)
    if d != "figures":
        shutil.copy(f, W)
shutil.copy(H + "/draw_final.py", C)
shutil.copytree(H + "/figure_s4", W + "/figure_s4")
B = next(b for b in (H + "/..", H + "/package", H + "/../package") if os.path.exists(b + "/src/place_dr/place.npz"))
P = B + "/src/place_dr"  # folder of the package
shutil.copy(P + "/place.py", W + "/place/place.py")
shutil.copy(P + "/place.npz", C + "got/place.npz")
shutil.copy(P + "/place.npz", W + "/place/place.npz")
MAP = {
    "rivals_compact.npz": "got/compact.npz",
    "final.json": "got/final.json",
    "deviations_rivals.csv": "sd/rivals.csv",
    "deviations_place.csv": "sd/place_fin.csv",
    "example_rivals.npz": "fig/ex_all_p100.npz",
    "example_place.npz": "fig/ex_place.npz",
    "word.npz": "fig/word.npz",
    "pub_rivals.npz": "fig/pub_rivals.npz",
    "pub_more.npz": "fig/pub_more.npz",
    "pub_place.npz": "fig/pub_place.npz",
    **{f"place_{i}.npz": f"got/sf{i}.npz" for i in (1, 2, 3)},
    **{f"more_{t}.csv": f"got/res/more_{t}.csv" for t in "GKNPS"},
}
for a, b in MAP.items():
    shutil.copy(R + a, C + b)
for f in glob.glob(R + "further/*"):
    shutil.copy(f, C)
for i in (0, 1):
    open(C + f"suggest_more_{i}.done", "w").close()  # the two parts of suggested_dimensions.py are complete
for k, n in {"P": "prediction_development", "Q": "prediction", "U": "public_data_sets", "R": "recordings"}.items():
    for a, b in (("rivals", "other_methods"), ("place_fin", "place")):
        for i, d in pd.read_csv(R + f"real/{n}_{b}.csv").groupby("item"):
            d.drop(columns="item").to_csv(C + f"real_data/{a}_{k}_{i}.csv", index=False)
env = dict(os.environ, PLACE_DIR=W, MPLBACKEND="Agg", PYTHONPATH=H + "/figures")


def run(*a):
    r = subprocess.run([sys.executable, *a], cwd=C, env=env, capture_output=True, text=True)
    print("ok    " if r.returncode == 0 else "FAILED", " ".join(a), flush=True)
    if r.returncode:
        print(r.stderr[-1500:])


run("table_simulation.py", "0", "got/sf1.npz", "got/sf2.npz", "got/sf3.npz")
run("table_real_data.py", "fin")
run("table_example.py", "fig/ex_all_p100.npz", "fig/ex_place.npz")
run("table_reported.py", "got/sf1.npz")
run("table_standard_deviations.py", "sd/rivals.csv", "sd/place_fin.csv", "suggest_sd_0.csv", "suggest_sd_1.csv")
run("table_stability.py")
run("table_data_sets.py")
run("table_analyses.py")
run("table_numbers.py")
run("table_errors.py")
run("table_twelve_methods.py")
run("table_books.py")
run("table_input.py")
for f in sorted(glob.glob(R + "tex/*.tex")):
    q = W + "/results/" + os.path.basename(f)
    same = os.path.exists(q) and open(q).read() == open(f).read()
    print("same as in the paper:" if same else "DIFFERENT OR MISSING:", os.path.basename(f))
if "tables" not in sys.argv:
    run("draw_final.py", "all")
    print("figures:", " ".join(sorted(os.listdir(W + "/paper_figures"))))
