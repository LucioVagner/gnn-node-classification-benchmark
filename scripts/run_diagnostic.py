"""Validation-selected matched-classifier feature/rewiring diagnostic."""
import argparse
import json
from pathlib import Path
import warnings
import time
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from benchmark.data import DATASETS, load_dataset, low_label_masks, mask_hash
from benchmark.models import metrics
from scripts.run_study import adjacency, operators, rewire, SEED, SPLITS

GRID=(0.01,0.1,1.0,10.0)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",required=True,choices=DATASETS)
    p.add_argument("--output",type=Path,default=Path("results/diagnostic"))
    p.add_argument("--data",type=Path,default=Path("data"))
    args=p.parse_args()
    d=load_dataset(args.dataset,args.data)
    x,y=d.x.numpy(),d.y.numpy()
    a=adjacency(d.edge_index.numpy(),len(y))
    g,_=operators(a)
    gx=g@x; ggx=g@gx
    cases={"Raw":x,"Hop1":gx,"Hop2":ggx,"Concat":np.concatenate((x,gx,ggx),axis=1)}
    meta={}
    for swaps,seed in [(1,42),(5,42),(5,43)]:
        b,info=rewire(a,seed,swaps)
        r,_=operators(b)
        key=f"Rewire{swaps}-s{seed}"
        cases[key]=r@(r@x)
        row,col=b.nonzero()
        valid=(y[row]>=0)&(y[col]>=0)
        info["edge_homophily"]=float(np.mean(y[row[valid]]==y[col[valid]]))
        meta[key]=info
    results=args.output/args.dataset
    results.mkdir(exist_ok=True,parents=True)
    (results/"rewire.json").write_text(json.dumps(meta,indent=2))
    for split in SPLITS:
        masks=low_label_masks(y,split,20)
        tr,va,te=masks
        for name,z in cases.items():
            path=results/f"{split}_{name}.json"
            if path.exists() and path.with_suffix(".npz").exists():
                continue
            start=time.perf_counter()
            scaler=StandardScaler().fit(z[tr])
            train=scaler.transform(z[tr]); val=scaler.transform(z[va])
            best=-1.; best_model=None; scores=[]
            for c in GRID:
                clf=LogisticRegression(C=c,max_iter=2000,random_state=SEED)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always",ConvergenceWarning)
                    clf.fit(train,y[tr])
                score=f1_score(y[va],clf.predict(val),labels=np.unique(y[y>=0]),average="macro",zero_division=0)
                scores.append({"C":c,"validation_macro_f1":score,"convergence_warnings":sum(issubclass(w.category,ConvergenceWarning) for w in caught)})
                if score>best:
                    chosen=c; best=score; best_model=clf
            pred=best_model.predict(scaler.transform(z[te]))
            row=dict(dataset=args.dataset,split_seed=split,representation=name,labels_per_class=20,
                     mask_hash=mask_hash(masks),chosen_c=chosen,validation_macro_f1=best,candidates=scores,
                     **metrics(y[te],pred,np.unique(y[y>=0])),elapsed_seconds=time.perf_counter()-start)
            np.savez_compressed(path.with_suffix(".npz"),train=np.flatnonzero(tr),val=np.flatnonzero(va),
                                test=np.flatnonzero(te),truth=y[te],prediction=pred)
            path.write_text(json.dumps(row,indent=2))
            print("DONE",args.dataset,split,name,round(row["macro_f1"],4),flush=True)
    print("COMPLETE",args.dataset,flush=True)
if __name__ == "__main__":
    main()
