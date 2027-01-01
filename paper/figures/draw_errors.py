"""Figure S3"""


def errors(folder, width=6.5, height=2.75):
    """What PLACE reports about the accuracy.  Left: reported and actual error of single observations, simulated data.  Right: reported proportion of the position and proportion of the neighbors that are kept after the addition of computed variables, 46 public data sets.  folder: the files of table_errors.py and table_data_sets.py"""
    import pandas as pd, matplotlib.pyplot as plt

    a, b = pd.read_csv(folder + "obserr_fig_all.csv"), pd.read_csv(folder + "obserr_fig_mech.csv")
    t = pd.read_csv(folder + "reported_46.csv")
    fig, (p, q) = plt.subplots(1, 2, figsize=(width, height), gridspec_kw=dict(wspace=0.38))
    lo, hi = 2.2e-4, 1.0
    p.plot([lo, hi], [lo, hi], color="#8A8F98", lw=0.8, zorder=1)
    p.scatter(b.reported, b.actual, s=9, c="#EBB3BD", lw=0, zorder=2, label="Single mechanism")
    p.scatter(a.reported, a.actual, s=30, c="#C8102E", lw=0.5, edgecolor="white", zorder=3, label="All mechanisms")
    p.set(xscale="log", yscale="log", xlim=(lo, hi), ylim=(lo, hi), xlabel="Reported error", ylabel="Actual error")
    p.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.2)
    q.scatter(t.reported, t.kept, s=17, c="#C8102E", lw=0.4, edgecolor="white", zorder=3, clip_on=False)
    k = [0, 0.25, 0.5, 0.75, 1]
    q.set(xlim=(0, 1), ylim=(0, 1), xticks=k, yticks=k, xlabel="Reported proportion of the position", ylabel="Proportion of neighbors kept")
    q.set_xticklabels([f"{v:g}" for v in k])
    q.set_yticklabels([f"{v:g}" for v in k])
    q.grid(color="#E3E6EA", lw=0.6, zorder=0)
    q.set_axisbelow(True)
    return fig, (p, q)
