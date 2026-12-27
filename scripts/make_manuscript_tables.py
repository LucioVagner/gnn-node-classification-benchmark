"""Populate article tables from the verified CSV records (never hand-enter scores)."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from benchmark.data import DATASETS
from scripts.run_study import PRIMARY
from scripts.summarize_study import DIAGNOSTIC

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--results",type=Path,default=Path("results/verified"))
    p.add_argument("--template",type=Path,default=Path("manuscript/journal/article.template.tex"))
    p.add_argument("--out",type=Path,default=Path("manuscript/journal/main.tex"))
    a=p.parse_args()
    df=pd.read_csv(a.results/"main_all_runs.csv")
    dg=pd.read_csv(a.results/"diagnostic_runs.csv")
    rb=pd.read_csv(a.results/"neural_robustness_runs.csv")
    data=pd.read_csv(a.results/"datasets.csv")
    main=df[df.labels_per_class==20]
    def score_rows(frame,group,order,metric):
        rows=[]
        for name in order:
            cells=[]
            for ds in DATASETS:
                values=frame[(frame.dataset==ds)&(frame[group]==name)][metric]*100
                cells.append(f"{values.mean():.1f} ({values.std(ddof=1):.1f})")
            rows.append(" & ".join([name,*cells])+r" \\")
        return "\n".join(rows)
    drows=[]
    for _,r in data.iterrows():
        drows.append(" & ".join([r.dataset,f"{r.nodes:,}",f"{r.labeled_nodes:,}",f"{r.undirected_nonloop_edges:,}",
                                str(r.features),str(r.classes),f"{r.edge_homophily:.3f}"])+r" \\")
    contrasts=[]
    for ds in DATASETS:
        z=dg[dg.dataset==ds].pivot(index="split_seed",columns="representation",values="macro_f1")
        vals=[(z.Hop2-z.Raw)*100,(z.Hop2-z["Rewire5-s42"])*100,(z.Concat-z.Hop2)*100]
        contrasts.append(" & ".join([ds,*[f"{v.mean():+.1f} ({v.std(ddof=1):.1f})" for v in vals]])+r" \\")
    rrows=[]
    for name in ("MLP","GCN","GraphSAGE"):
        for profile in ("seed43","alt"):
            cells=[]
            for ds in DATASETS:
                vals=rb[(rb.model==name)&(rb.profile==profile)&(rb.dataset==ds)].paired_macro_f1_delta*100
                cells.append(f"{vals.mean():+.1f}")
            rrows.append(" & ".join([name,profile,*cells])+r" \\")
    subst={"@@DATASET_ROWS@@":"\n".join(drows),"@@MAIN_F1@@":score_rows(main,"model",PRIMARY,"macro_f1"),
           "@@MAIN_ACC@@":score_rows(main,"model",PRIMARY,"accuracy"),
           "@@DIAG_F1@@":score_rows(dg,"representation",DIAGNOSTIC,"macro_f1"),"@@CONTRASTS@@":"\n".join(contrasts),
           "@@ROBUST_ROWS@@":"\n".join(rrows)}
    source=a.template.read_text()
    for key,value in subst.items():
        assert source.count(key)==1,key
        source=source.replace(key,value)
    assert "@@" not in source
    a.out.write_text(source)
if __name__=="__main__":
    main()
