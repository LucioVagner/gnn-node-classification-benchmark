"""Plot the measured paired differences for the two modern models with nulls."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results/verified"))
    a=p.parse_args()
    with (a.results/"modern_contrasts.csv").open() as f: rows=list(csv.DictReader(f))
    colors={"GPR-GNN":"#3267a8","c-IGNN":"#c36b12"}
    datasets=["Cora","CiteSeer","PubMed","Roman-empire","Amazon-ratings"]
    fig,axes=plt.subplots(1,2,figsize=(9.2,4.1),sharey=True)
    for ax,field,sd,label in zip(axes,["vs_mlp_mean_pp","vs_null_mean_pp"],["vs_mlp_sd_pp","vs_null_sd_pp"],
                               ["Original model − MLP (pp)","Original − rewired model (pp)"]):
        for model,offset in [("GPR-GNN",-.13),("c-IGNN",.13)]:
            rs=[next(r for r in rows if r["dataset"]==d and r["model"]==model) for d in datasets]
            ax.errorbar([float(r[field]) for r in rs],np.arange(5)+offset,
                        xerr=[float(r[sd]) for r in rs],fmt="o",ms=5,capsize=3,label=model,
                        color=colors[model],alpha=.93)
        ax.axvline(0,c="0.4",ls="--",lw=1)
        ax.grid(axis="x",alpha=.18)
        ax.set_xlabel(label,fontsize=10)
        ax.set_yticks(np.arange(5),datasets,fontsize=10)
        ax.spines[["top","right"]].set_visible(False)
    axes[0].invert_yaxis()
    axes[1].legend(frameon=False,loc="lower right",fontsize=9)
    fig.tight_layout()
    fig.savefig(a.results/"modern_contrasts.pdf",bbox_inches="tight")
    fig.savefig(a.results/"modern_contrasts.png",dpi=200,bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__": main()
