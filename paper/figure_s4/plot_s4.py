"""Figure S4 from the errors of every data set.

Usage: python plot_s4.py errors.csv output_directory
The table has the columns type, strength, p, rep, method, risk for all 450 data sets.
Requires Python 3, NumPy, pandas and Matplotlib.
"""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TYPES = ["mean", "variance", "skewness", "factor 1", "factor 3"]
TITLES = ["Means", "Variances", "Skewness", "One factor", "Three factors"]
XLABS = ["Difference", "Ratio", "Absolute value", "Proportion of signal", "Proportion of signal"]
XTICKS = [[.1,.2,.4,.8], [1.2,1.5,2,3], [.1,.2,.4,.8], [.01,.1,.5], [.01,.1,.5]]
SIZES = [100, 500]
GROUP = ["type", "p", "strength", "method"]
KEY = GROUP + ["rep"]
METHODS = ["posterior", "PLACE", "PCA"]
INK, GRAY, RED, BLUE = "#101923", "#808B98", "#C8102E", "#1F4E9E"
PAPER = [("posterior", "Estimated posterior mean", "black", "s", ":", 1.3, 3.0),
         ("PCA", "PCA", BLUE, "^", "-", 1., 3.2),
         ("PLACE", "PLACE", RED, "o", "-", 1.6, 3.4)]


def read(path):
    a = pd.read_csv(path, usecols=KEY+["risk"], float_precision="round_trip")
    target = [(t,p,s,m,b) for t in TYPES for p in SIZES
              for s in ([.25,.5,1.,2.,4.,8.] if t in TYPES[:3] else [.01,.02,.05,.10,.20,.50])
              for m in METHODS for b in range(10 if p==100 else 5)]
    y = a.set_index(KEY,verify_integrity=True)["risk"].sort_index()
    if set(y.index)!=set(target):
        raise ValueError(f"Unexpected data in {path}. First missing keys: {list(set(target)-set(y.index))[:3]}")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError(f"Non-finite or negative risk in {path}.")
    return y


def axis_values(j, p, s):
    # The figure shows effect sizes, not the index of the strength in the simulation.
    k = np.sqrt(100*np.asarray(s,dtype=float)/p)
    if j==0:
        return .33*k
    if j==1:
        return np.exp(2*np.arctanh(.24)*k)
    if j==2:
        return .41*k
    return np.asarray(s,dtype=float)


def setup_axis(a,i,j,screen):
    a.set_xscale("log")
    a.set_ylim(-.04,1.18)
    a.set_yticks([0,.5,1.])
    a.set_xticks(XTICKS[j], [f"{x:g}" for x in XTICKS[j]])
    limits=(axis_values(j,500,[.25])[0],axis_values(j,100,[8.])[0]) if j<3 else (.01,.5)
    expand=(limits[1]/limits[0])**.05
    a.set_xlim(limits[0]/expand,limits[1]*expand)
    a.minorticks_off()
    a.spines[["top","right"]].set_visible(False)
    a.tick_params(axis="both", labelsize=9.1 if screen else 7, length=3.0, pad=2.8 if screen else 3.5)
    if screen:
        a.spines[["left","bottom"]].set(color="#A7B4BF", linewidth=.7)
        a.grid(axis="y",color="#DDE4EA",lw=.65,zorder=0)
        a.tick_params(color="#92A0AD",labelcolor="#37495A")
    if not i:
        a.set_title(TITLES[j],fontsize=12 if screen else 8,
                    color=INK if screen else "black",
                    fontweight="semibold" if screen else "normal",pad=6 if screen else 3)
    else:
        a.set_xlabel(XLABS[j],fontsize=10 if screen else 7.5,
                     color=INK if screen else "black",labelpad=4)
    if not j:
        a.set_ylabel(f"Error, $p = {SIZES[i]}$",fontsize=10.5 if screen else 7.5,
                     color=INK if screen else "black",labelpad=5.5 if screen else 4)


def panel(summary,t,p,m):
    q = summary.loc[(t,p)].xs(m,level="method").sort_index()
    x = axis_values(TYPES.index(t),p,q.index)
    return x,q["mean"].to_numpy(),q["sem"].to_numpy()


def export(fig,stem,dpi):
    fig.savefig(stem.with_suffix(".pdf"),metadata={"Creator":"Figure S4 / Matplotlib","CreationDate":None})
    fig.savefig(stem.with_suffix(".png"),dpi=dpi)
    plt.close(fig)


def manuscript(summary,out):
    fig,axes=plt.subplots(2,5,figsize=(469.614394/72,261.648125/72),sharex="col",sharey=True)
    fig.subplots_adjust(left=36.825/469.614394,right=460.365/469.614394,
                        bottom=43.77/261.648125,top=245.37/261.648125,wspace=.12,hspace=.14)
    for i,p in enumerate(SIZES):
        for j,t in enumerate(TYPES):
            a=axes[i,j]
            for m,lab,color,marker,ls,lw,ms in PAPER:
                x,y,se=panel(summary,t,p,m)
                a.errorbar(x,y,yerr=se,color=color,marker=marker,ls=ls,lw=lw,
                           ms=ms,mew=0,elinewidth=.6,capsize=0,label=lab,zorder=3+(m=="PLACE"))
            setup_axis(a,i,j,False)
    h,l=axes[0,0].get_legend_handles_labels()
    fig.legend([h[i] for i in (0,2,1)],[l[i] for i in (0,2,1)],loc="lower center",
               bbox_to_anchor=(.53,.027),ncol=3,fontsize=7.5,handlelength=2.6,
               columnspacing=2.2,frameon=False,borderaxespad=0)
    export(fig,out/"posterior",300)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("errors",type=Path)
    parser.add_argument("outdir",type=Path)
    args=parser.parse_args()
    args.outdir.mkdir(parents=True,exist_ok=True)
    summary=read(args.errors).groupby(level=GROUP).agg(["mean","sem"]).sort_index()
    with plt.rc_context({"font.family":"DejaVu Sans","pdf.fonttype":42,"ps.fonttype":42,
                         "axes.linewidth":.6,"xtick.major.width":.6,"ytick.major.width":.6,
                         "figure.facecolor":"white","savefig.facecolor":"white","savefig.bbox":None}):
        manuscript(summary,args.outdir)


if __name__=="__main__":
    main()
