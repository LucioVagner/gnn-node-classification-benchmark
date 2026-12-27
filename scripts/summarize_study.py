"""Verify every held-out prediction, split and summary; regenerate tables and figures."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark.data import DATASETS, graph_statistics, load_dataset, low_label_masks, mask_hash
from benchmark.models import metrics
from scripts.run_study import PRIMARY, SENSITIVITY, SPLITS

DIAGNOSTIC=("Raw","Hop1","Hop2","Concat","Rewire1-s42","Rewire5-s42","Rewire5-s43")

def validate_group(root,ds,y,expected,diagnostic=False):
    rows=[]
    for seed,budget,method in expected:
        path=root/ds/(f"{seed}_{method}.json" if diagnostic else f"{seed}_{budget}_{method}.json")
        row=json.loads(path.read_text())
        assert (row["dataset"],row["split_seed"],row["labels_per_class"])==(ds,seed,budget),path
        assert row["representation" if diagnostic else "model"]==method,path
        masks=low_label_masks(y,seed,budget)
        assert mask_hash(masks)==row["mask_hash"],path
        with np.load(path.with_suffix(".npz"),allow_pickle=False) as detail:
            for i,nm in enumerate(("train","val","test")):
                np.testing.assert_array_equal(detail[nm],np.flatnonzero(masks[i]),err_msg=str(path))
            np.testing.assert_array_equal(detail["truth"],y[masks[2]],err_msg=str(path))
            assert np.isin(detail["prediction"],np.unique(y[y>=0])).all(),path
            values=metrics(detail["truth"],detail["prediction"],np.unique(y[y>=0]))
            for name,v in values.items():
                assert abs(v-row[name])<1e-12,path
        if diagnostic:
            assert max(row["candidates"],key=lambda c:c["validation_macro_f1"])["C"]==row["chosen_c"],path
        elif "best_epoch" in row:
            assert 1<=row["best_epoch"]<=row["epochs_executed"]<=150,path
        rows.append(row)
    assert len(list((root/ds).glob("*.npz")))==len(expected),ds
    return rows

def summarize(df,key):
    return df.groupby(["dataset",key],sort=False)[["accuracy","macro_f1"]].agg(["mean","std","count"])

def plot(p,d,b,out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    colors={"Features-LogReg":"#636e7b","Features-RF":"#7d8996","MLP":"#475569","GCN":"#17647d",
            "GraphSAGE":"#208c8c","SGC-LogReg":"#5d5794","Walk-RF":"#bd802e","Fusion-RF":"#ce9d38",
            "GCN-Rewired":"#ad4d5b","SGC-Rewired":"#cb7883"}
    names=list(PRIMARY)
    fig,axes=plt.subplots(2,3,figsize=(8.0,6.9),sharey=True,sharex=True)
    axes=axes.ravel()
    for ax,ds in zip(axes,DATASETS):
        data=p[p.dataset==ds].groupby("model").macro_f1
        for i,m in enumerate(names):
            vals=data.get_group(m).to_numpy()*100
            ax.scatter(vals,[i]*len(vals),s=12,alpha=.45,color=colors[m])
            ax.errorbar(vals.mean(),i,xerr=vals.std(ddof=1),fmt="o",ms=5,
                        color=colors[m],capsize=3,linewidth=1.6)
        ax.set_title(ds)
        ax.set_xlim(0,100)
        ax.set_xticks([0,25,50,75,100])
        ax.grid(axis="x",alpha=.22)
        ax.set_yticks(range(len(names)),names)
    axes[0].invert_yaxis()
    axes[-1].axis("off")
    fig.supxlabel("Macro-F1 (%)")
    fig.tight_layout()
    fig.savefig(out/"main_macro_f1.pdf",bbox_inches="tight")
    fig.savefig(out/"main_macro_f1.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(8.0,5.5),sharex=True,sharey=True)
    axes=axes.ravel()
    refs=["Raw","Hop1","Hop2","Concat","Rewire1-s42","Rewire5-s42","Rewire5-s43"]
    labels=["Raw","1-hop","2-hop","Concat","1 swap","5 swaps","5 swaps*"]
    for ax,ds in zip(axes,DATASETS):
        sub=d[d.dataset==ds]
        means=sub.groupby("representation").macro_f1.mean().reindex(refs)*100
        std=sub.groupby("representation").macro_f1.std().reindex(refs)*100
        ax.barh(np.arange(len(refs)),means,color=["#636e7b","#208c8c","#17647d","#5d5794","#e8adad","#ad4d5b","#ad4d5b"],
               alpha=.95,xerr=std,capsize=2)
        ax.set_yticks(range(len(refs)),labels)
        ax.set_title(ds)
        ax.set_xlim(0,100)
        ax.set_xticks([0,25,50,75,100])
        ax.grid(axis="x",alpha=.18)
    axes[0].invert_yaxis()
    axes[-1].axis("off")
    fig.supxlabel("Macro-F1 (%)")
    fig.tight_layout()
    fig.savefig(out/"diagnostic.pdf",bbox_inches="tight")
    fig.savefig(out/"diagnostic.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(8.0,5.4),sharey=True)
    axes=axes.ravel()
    for ax,ds in zip(axes,DATASETS):
        for m in SENSITIVITY:
            sub=b[(b.dataset==ds)&(b.model==m)].groupby("labels_per_class").macro_f1
            mean=sub.mean()*100
            ax.errorbar(mean.index,mean,yerr=sub.std()*100,marker="o",label=m,color=colors[m],capsize=3)
        ax.set_title(ds); ax.set_xticks([5,20,50]); ax.set_ylim(0,100); ax.grid(alpha=.2)
    axes[-1].axis("off")
    handles,labels=axes[0].get_legend_handles_labels()
    axes[-1].legend(handles,labels,loc="center",frameon=False)
    fig.supylabel("Macro-F1 (%)")
    fig.supxlabel("Training labels per class")
    fig.tight_layout()
    fig.savefig(out/"label_budget.pdf",bbox_inches="tight")
    fig.savefig(out/"label_budget.png",dpi=180,bbox_inches="tight")
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data",type=Path,default=Path("data"))
    ap.add_argument("--study",type=Path,default=Path("results/study"))
    ap.add_argument("--diagnostics",type=Path,default=Path("results/diagnostic"))
    ap.add_argument("--output",type=Path,default=Path("results/verified"))
    args=ap.parse_args()
    out=args.output; out.mkdir(parents=True,exist_ok=True)
    stats=[]; all_primary=[]; all_diagnostic=[]
    for ds in DATASETS:
        data=load_dataset(ds,args.data); y=data.y.numpy()
        stats.append(dict(dataset=ds,**graph_statistics(data)))
        expect=[(seed,20,m) for seed in SPLITS for m in PRIMARY]+[(seed,b,m) for b in (5,50) for seed in SPLITS[:3] for m in SENSITIVITY]
        all_primary.extend(validate_group(args.study,ds,y,expect))
        all_diagnostic.extend(validate_group(args.diagnostics,ds,y,[(seed,20,r) for seed in SPLITS for r in DIAGNOSTIC],True))
        print("VERIFIED",ds,len(expect),len(SPLITS)*len(DIAGNOSTIC),flush=True)
    df=pd.DataFrame(all_primary); dg=pd.DataFrame(all_diagnostic)
    assert len(df)==340 and len(dg)==175
    primary=df[df.labels_per_class==20]
    budget=df[df.model.isin(SENSITIVITY)&df.split_seed.isin(SPLITS[:3])]
    stats=pd.DataFrame(stats)
    stats.to_csv(out/"datasets.csv",index=False)
    df.to_csv(out/"main_all_runs.csv",index=False); dg.to_csv(out/"diagnostic_runs.csv",index=False)
    summarize(primary,"model").to_csv(out/"main_summary.csv")
    summarize(dg,"representation").to_csv(out/"diagnostic_summary.csv")
    budget.groupby(["dataset","labels_per_class","model"])[["accuracy","macro_f1"]].agg(["mean","std","count"]).to_csv(out/"budget_summary.csv")
    contrasts=[]
    for ds in DATASETS:
        v=primary[primary.dataset==ds].pivot(index="split_seed",columns="model",values="macro_f1")
        for a,b in (("GCN","MLP"),("GraphSAGE","MLP"),("GCN","GCN-Rewired"),("SGC-LogReg","SGC-Rewired"),
                    ("SGC-LogReg","Features-LogReg"),("Walk-RF","Features-RF"),("Fusion-RF","Features-RF")):
            diff=v[a]-v[b]
            contrasts.append(dict(dataset=ds,contrast=f"{a} - {b}",mean=diff.mean(),sd=diff.std(),min=diff.min(),
                                  max=diff.max(),positive_splits=int((diff>0).sum()),n=len(diff)))
        v=dg[dg.dataset==ds].pivot(index="split_seed",columns="representation",values="macro_f1")
        for a,b in (("Hop1","Raw"),("Hop2","Raw"),("Concat","Raw"),("Concat","Hop2"),("Hop2","Rewire1-s42"),
                    ("Hop2","Rewire5-s42"),("Hop2","Rewire5-s43")):
            diff=v[a]-v[b]
            contrasts.append(dict(dataset=ds,contrast=f"{a} - {b}",mean=diff.mean(),sd=diff.std(),min=diff.min(),
                                  max=diff.max(),positive_splits=int((diff>0).sum()),n=len(diff)))
    pd.DataFrame(contrasts).to_csv(out/"paired_contrasts.csv",index=False)
    plot(primary,dg,budget,out)
    print("VERIFIED total 515 records; all predictions, split memberships, scores and selection choices checked.")
    print("PRIMARY MACRO-F1 %\n",primary.pivot_table(index="model",columns="dataset",values="macro_f1").mul(100).round(2).to_string())
    print("DIAGNOSTIC MACRO-F1 %\n",dg.pivot_table(index="representation",columns="dataset",values="macro_f1").mul(100).round(2).to_string())
    print("BUDGET MACRO-F1 %\n",budget.pivot_table(index=["model","labels_per_class"],columns="dataset",values="macro_f1").mul(100).round(2).to_string())
    print("DIAGNOSTIC CONVERGENCE WARNINGS",sum(c["convergence_warnings"] for row in all_diagnostic for c in row["candidates"]))
    print("PRIMARY WARNINGS",df.convergence_warnings.fillna(0).sum())
if __name__=="__main__":
    main()
