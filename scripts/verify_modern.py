"""Independently audit the selected records and generate all extension tables."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from benchmark.data import DATASETS,load_dataset,low_label_masks,mask_hash
from benchmark.models import metrics
from scripts.run_study import SPLITS,sha256
from scripts.run_modern import CLASSICS, MODERN, NULLS,PROFILES


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer=csv.DictWriter(f,fieldnames=records[0].keys())
        writer.writeheader(); writer.writerows(records)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--results",type=Path,default=Path("results"))
    a=p.parse_args()
    base=a.results
    rows=[]; by={}; total_new_fits=0
    for dataset in DATASETS:
        data=load_dataset(dataset,a.data)
        y=data.y.numpy()
        labels=np.unique(y[y>=0])
        hashes={p.name:sha256(p) for p in (a.data/dataset).glob("**/raw/*") if p.is_file()}
        assert hashes==json.loads((base/"study"/dataset/"metadata.json").read_text())["raw_sha256"]
        for split in SPLITS:
            masks=low_label_masks(y,split,20)
            ref=base/"study"/dataset/f"{split}_20_MLP.npz"
            with np.load(ref,allow_pickle=False) as old:
                for k,m in zip(("train","val","test"),masks): np.testing.assert_array_equal(old[k],np.flatnonzero(m))
                np.testing.assert_array_equal(old["truth"],y[masks[2]])
            for regime,names in [("original",CLASSICS+MODERN),("rewired",NULLS)]:
                for model in names:
                    path=base/"modern"/dataset/f"{split}_{model}_{regime}.json"
                    row=json.loads(path.read_text())
                    assert (row["dataset"],row["split_seed"],row["model"],row["regime"])==(dataset,split,model,regime)
                    assert row["model_seed"]==42 and row["labels_per_class"]==20
                    assert row["mask_hash"]==mask_hash(masks)
                    cand=row["candidates"]
                    assert [r["profile"] for r in cand]==list(PROFILES)
                    assert all(np.isfinite(r["validation_loss"]) for r in cand)
                    for r in cand:
                        assert r["configuration"]==PROFILES[r["profile"]]
                        assert 1<=r["best_epoch"]<=r["epochs_executed"]<=150
                        if r["source"]!="new_fit":
                            old=json.loads((base/r["source"]).read_text())
                            assert old["mask_hash"]==row["mask_hash"]
                            for field in ("validation_loss","best_epoch","epochs_executed"):
                                assert old[field]==r[field]
                        else: total_new_fits+=1
                    winner=min(cand,key=lambda r:r["validation_loss"])
                    assert row["selected"]==winner["profile"]
                    with np.load(path.with_suffix(".npz"),allow_pickle=False) as arr:
                        for k,m in zip(("train","val","test"),masks): np.testing.assert_array_equal(arr[k],np.flatnonzero(m))
                        np.testing.assert_array_equal(arr["truth"],y[masks[2]])
                        assert np.isin(arr["prediction"],labels).all()
                        if winner["source"]!="new_fit":
                            with np.load((base/winner["source"]).with_suffix(".npz"),allow_pickle=False) as old:
                                np.testing.assert_array_equal(arr["prediction"],old["prediction"])
                        for k,v in metrics(arr["truth"],arr["prediction"],labels).items():
                            assert abs(row[k]-v)<1e-12
                    item=dict(dataset=dataset,split_seed=split,model=model,regime=regime,
                              mask_hash=row["mask_hash"],selected=row["selected"],
                              validation_loss=winner["validation_loss"],selected_source=winner["source"],
                              fixed_validation_loss=cand[0]["validation_loss"],alt_validation_loss=cand[1]["validation_loss"],
                              macro_f1=row["macro_f1"],accuracy=row["accuracy"])
                    rows.append(item); by[dataset,split,model,regime]=item
        print("VERIFIED",dataset,40)
    assert len(rows)==200
    out=base/"verified"; out.mkdir(exist_ok=True)
    write_csv(out/"modern_runs.csv",rows)
    sums=[]; contrasts=[]
    for d in DATASETS:
        for regime,names in (("original",CLASSICS+MODERN),("rewired",NULLS)):
            for model in names:
                rr=[by[d,s,model,regime] for s in SPLITS]
                macro=[r["macro_f1"]*100 for r in rr]; acc=[r["accuracy"]*100 for r in rr]
                sums.append(dict(dataset=d,model=model,regime=regime,n=len(rr),macro_f1_mean_pct=mean(macro),
                    macro_f1_sd_pct=stdev(macro),accuracy_mean_pct=mean(acc),accuracy_sd_pct=stdev(acc),
                    fixed_selected=sum(r["selected"]=="fixed" for r in rr)))
        for model in MODERN:
            b=[100*(by[d,s,model,"original"]["macro_f1"]-by[d,s,"MLP","original"]["macro_f1"]) for s in SPLITS]
            e=[100*(by[d,s,model,"original"]["macro_f1"]-by[d,s,model,"rewired"]["macro_f1"]) for s in SPLITS] if model in NULLS else []
            contrasts.append(dict(dataset=d,model=model,vs_mlp_mean_pp=mean(b),vs_mlp_sd_pp=stdev(b),
                vs_mlp_positive=sum(v>0 for v in b),
                vs_null_mean_pp=mean(e) if e else "",vs_null_sd_pp=stdev(e) if e else "",
                vs_null_positive=sum(v>0 for v in e) if e else ""))
    write_csv(out/"modern_summary.csv",sums); write_csv(out/"modern_contrasts.csv",contrasts)
    n_new=sum(r["selected_source"]=="new_fit" for r in rows)
    n_new_arch=sum(r["model"] in MODERN for r in rows)
    print("Selected records:",len(rows),"of which",n_new_arch,"new architecture records;",
          n_new,"newly fitted winners;",total_new_fits,"new candidate fits.")
    print("Prior results reused:",len(rows)-n_new)
    for r in sums:
        if r["regime"]=="original":
            print(r["dataset"],r["model"],round(r["macro_f1_mean_pct"],2),round(r["macro_f1_sd_pct"],2))
    for r in contrasts:
        print("CONTRAST",r["dataset"],r["model"],round(r["vs_mlp_mean_pp"],2),r["vs_null_mean_pp"])

if __name__=="__main__": main()
