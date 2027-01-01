"""Figures of the paper from the stored results.   python draw_final.py WHICH      WHICH: all, or some of example,word,signals,tails,stability,prediction,groups,public,errors,scheme,posterior
The programs in `figures` draw the figures. This program gives them the files with the results. rebuild.py puts these files into the folder PLACE_DIR/.cache
"""

import os, sys, subprocess, numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = os.environ["PLACE_DIR"]
C = W + "/.cache/"
F = C + "fig/"
sys.path.insert(0, F)
OUT = os.environ.get("OUT", W + "/paper_figures/")
os.makedirs(OUT, exist_ok=True)
ALL = [
    "example",
    "word",
    "signals",
    "tails",
    "stability",
    "prediction",
    "groups",
    "public",
    "errors",
    "scheme",
    "posterior",
]
which = ALL if sys.argv[1] == "all" else sys.argv[1].split(",")
from style import *


def ex(f):
    exec(open(F + f).read(), globals())


if "example" in which:
    ex("draw_example.py")
    first(F + "ex_all_p100.npz", F + "ex_place.npz", OUT + "example.png")  # Figure 1
if "word" in which:  # Figure S6
    ex("draw_word.py")
    ROWS = [
        ("means", "Means"),
        ("outliers", "Outliers"),
        ("few informative variables", "Few informative\nvariables"),
        ("computed variables", "Computed\nvariables"),
    ]
    word(F + "word.npz", OUT + "word.png")
if "stability" in which:
    ex("draw_stability.py")
    apply_figure_style(sizes=(8, 7.5, 7))
    fig = stability(C + "stable_46.csv", C + "stable_baseball_players.npz")[0]
    fig.savefig(OUT + "stability.pdf", dpi=400)
    plt.close(fig)  # Figure 3, after table_data_sets.py
if "prediction" in which:
    ex("draw_prediction.py")
    apply_figure_style(sizes=(8, 7.5, 7))
    fig = prediction(C + "pred_units_Q.csv")[0]
    fig.savefig(OUT + "prediction.pdf")
    plt.close(fig)  # not in the paper
if "groups" in which or "public" in which:  # Figure 4, and a figure with the other three data sets
    ex("draw_groups.py")
    apply_figure_style(frame="none", sizes=(8, 7.5, 7))
    Q = [F + "pub_rivals.npz", F + "pub_more.npz", F + "pub_place.npz"]
    for n, f, r in (("groups", groups, 360), ("public", public, 400)):
        if n in which:
            fig = f(Q)[0]
            fig.savefig(OUT + n + ".png", dpi=r)
            plt.close(fig)
if "scheme" in which:
    ex("scheme.py")
    scheme(C + "got/place.npz", OUT + "scheme.png", W)
    plt.close("all")  # Figure S1
if "errors" in which:
    ex("draw_errors.py")
    apply_figure_style(sizes=(8, 7.5, 7))
    fig = errors(C)[0]
    fig.savefig(OUT + "errors.pdf")
    plt.close(fig)  # Figure S3, after table_errors.py and table_data_sets.py
if "posterior" in which:
    subprocess.run(
        [sys.executable, "plot_s4.py", "errors.csv", OUT + "posterior"], check=True, cwd=W + "/figure_s4"
    )  # Figure S4
if "tails" in which:
    ex("draw_signals.py")
    tails(F + "tails.npz", OUT + "tails.pdf")  # not in the paper, after table_simulation.py
if "signals" in which:
    ex("draw_signals.py")
    signals(F + "signals.npz", OUT + "signals.pdf")  # Figure 2, after table_simulation.py
