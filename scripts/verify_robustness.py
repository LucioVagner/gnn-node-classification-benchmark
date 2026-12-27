"""Check all robustness records against the primary split and recompute metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark.data import DATASETS,load_dataset,low_label_masks,mask_hash
from benchmark.models import metrics
from scripts.run_study import SPLITS
from scripts.run_neural_robustness import PROFILES
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--study",type=Path,default=Path("results/study"))
    p.add_argument("--robust",type=Path,default=Path("results/neural_robustness"))
    p.add_argument("--output",type=Path,default=Path("results/verified"))
    a=p.parse_args(); rows=[]
    for ds in DATASETS:
        y=load_dataset(ds,a.data).y.numpy()
        for seed in SPLITS[:3]:
            masks=low_label_masks(y,seed,20)
            for model in ("MLP","GCN","GraphSAGE"):
                baseline=json.loads((a.study/ds/f"{seed}_20_{model}.json").read_text())
                for profile,(model_seed,cfg) in PROFILES.items():
                    path=a.robust/ds/f"{seed}_{model}_{profile}.json"
                    row=json.loads(path.read_text())
                    assert row["dataset"]==ds and row["split_seed"]==seed and row["model"]==model and row["profile"]==profile
                    assert row["model_seed"]==model_seed and row["configuration"]==cfg
                    assert row["mask_hash"]==mask_hash(masks)==baseline["mask_hash"]
                    with np.load(path.with_suffix(".npz"),allow_pickle=False) as detail:
                        for i,key in enumerate(("train","val","test")):
                            np.testing.assert_array_equal(detail[key],np.flatnonzero(masks[i]))
                        np.testing.assert_array_equal(detail["truth"],y[masks[2]])
                        assert np.isin(detail["prediction"],np.unique(y[y>=0])).all()
                        for k,v in metrics(detail["truth"],detail["prediction"],np.unique(y[y>=0])).items():
                            assert abs(row[k]-v)<1e-12
                    rows.append(dict(**row,paired_macro_f1_delta=row["macro_f1"]-baseline["macro_f1"],
                                     baseline_macro_f1=baseline["macro_f1"]))
        assert len(list((a.robust/ds).glob("*.npz")))==18
        print("VERIFIED",ds,18)
    df=pd.DataFrame(rows); assert len(df)==90
    df.to_csv(a.output/"neural_robustness_runs.csv",index=False)
    summary=df.groupby(["dataset","model","profile"])[["macro_f1","paired_macro_f1_delta"]].agg(["mean","std","min","max","count"])
    summary.to_csv(a.output/"neural_robustness_summary.csv")
    print("Verified",len(df),"robustness records")
    print(df.groupby(["model","profile"])["paired_macro_f1_delta"].agg(["mean","min","max"]).mul(100).round(2))
    print("Mean paired perturbations (pp) per dataset and model:\n",df.pivot_table(index=["model","profile"],columns="dataset",values="paired_macro_f1_delta").mul(100).round(2).to_string())
if __name__=="__main__":
    main()
