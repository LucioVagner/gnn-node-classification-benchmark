"""Plot paired graph-benefit and edge-arrangement contrasts from verified scores."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results/verified"))
    args=p.parse_args(); out=args.results
    df=pd.read_csv(out/"diagnostic_runs.csv")
    colors={"Cora":"#17647d","CiteSeer":"#5d5794","PubMed":"#208c8c","Roman-empire":"#ad4d5b","Amazon-ratings":"#bd802e"}
    offsets={"Cora":(-3,10),"CiteSeer":(-8,10),"PubMed":(8,-10),"Roman-empire":(-8,14),"Amazon-ratings":(6,9)}
    fig,ax=plt.subplots(figsize=(7.2,4.8))
    for ds,sub in df.groupby("dataset"):
        piv=sub.pivot(index="split_seed",columns="representation",values="macro_f1")
        x=(piv.Hop2-piv.Raw)*100
        y=(piv.Hop2-piv["Rewire5-s42"])*100
        ax.scatter(x,y,c=colors[ds],s=22,alpha=.3)
        ax.errorbar(x.mean(),y.mean(),xerr=x.std(ddof=1),yerr=y.std(ddof=1),fmt="o",ms=7,
                    color=colors[ds],capsize=3,linewidth=1.4)
        ax.annotate(ds,(x.mean(),y.mean()),xytext=offsets[ds],textcoords="offset points",fontsize=9,
                    ha="right" if ds=="Roman-empire" else "left")
    ax.axvline(0,color="#697580",ls="--",lw=.8)
    ax.axhline(0,color="#697580",ls="--",lw=.8)
    ax.set_xlim(-28,27); ax.set_ylim(-8,58)
    ax.set_xlabel("Graph benefit: two-hop minus raw features (pp Macro-F1)")
    ax.set_ylabel("Edge-arrangement contrast:\noriginal minus degree-preserved rewiring (pp)")
    ax.grid(alpha=.15)
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(out/"contrast_map.pdf",bbox_inches="tight")
    fig.savefig(out/"contrast_map.png",dpi=180,bbox_inches="tight")
if __name__=="__main__":
    main()
