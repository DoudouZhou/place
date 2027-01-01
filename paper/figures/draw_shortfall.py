"""One figure for all methods and mechanisms: distance of every method from the best method for each mechanism.   shortfall(csv, out)
csv: average proportion of the 20 nearest neighbors that is recovered, one row for each of the 21 mechanisms (p = 100) and one column for each of the 22 outputs"""
def shortfall(csv, width=6.5, height=3.75):
    import numpy as np, pandas as pd, matplotlib.pyplot as plt
    T = pd.read_csv(csv, index_col=0); S = T.rsub(T.max(axis=1), axis=0); A = T.mean(); names = sorted(T.columns, key=lambda c: (-A[c], S[c].max())); n = len(names)
    fig, ax = plt.subplots(figsize=(width, height)); fig.subplots_adjust(left=.215, right=.905, top=.915, bottom=.105)
    for i, c in enumerate(names):
        own = c.startswith("PLACE"); col = "#C8102E" if own else "#1F4E9E"; y = n - 1 - i
        ax.axhline(y, color="#E3E6EA", lw=.5, zorder=0); ax.scatter(S[c], np.full(len(T), y), s=13, c=col, alpha=.6, lw=0, zorder=3, clip_on=False)
        ax.text(1.02, y, "%.2f" % A[c], transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=7, color=col if own else "black", weight="bold" if c == "PLACE" else "normal")
    ax.text(1.02, n - .1, "Average\nrecovered", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7)
    ax.set_yticks(range(n)); ax.set_yticklabels(names[::-1], fontsize=7)
    for t in ax.get_yticklabels():
        if t.get_text().startswith("PLACE"): t.set_color("#C8102E")
        if t.get_text() == "PLACE": t.set_weight("bold")
    ax.set_ylim(-.6, n - .4); ax.set_xlim(-.008, .65); ax.set_xticks([0, .1, .2, .3, .4, .5, .6]); ax.set_xticklabels(["0", "0.1", "0.2", "0.3", "0.4", "0.5", "0.6"]); ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Difference from the most accurate method for each mechanism", fontsize=7.5)
    for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
    return fig, S, A
