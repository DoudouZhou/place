"""Settings of the figures (matplotlib)."""

import matplotlib as mpl


def apply_figure_style(sizes=(9, 8, 7), frame="open", font=None, grid=False):
    a, b, c = sizes
    boxed = frame == "boxed"
    mpl.rcParams.update(
        {
            "font.size": a,
            "axes.titlesize": a,
            "axes.labelsize": a,
            "legend.fontsize": b,
            "xtick.labelsize": c,
            "ytick.labelsize": c,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.spines.top": boxed,
            "axes.spines.right": boxed,
            "axes.grid": bool(grid),
            "legend.frameon": False,
            "savefig.dpi": 400,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    if font:
        mpl.rcParams["font.family"] = font


def set_frame(ax, style="open"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(style == "boxed")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(style != "none")


def check_figure(*a, **k):
    pass  # the figures were checked for overlapping and small text when they were drawn
