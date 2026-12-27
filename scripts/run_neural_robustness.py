"""Repeat three neural baselines with one alternative initialization and configuration."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from benchmark.data import DATASETS,load_dataset,low_label_masks,mask_hash
from benchmark.models import metrics
from scripts.run_study import CONFIG,SPLITS,adjacency,operators,torch_sparse,neural_predict

PROFILES={"seed43":(43,CONFIG.copy()),"alt":(42,CONFIG|{"dropout":0.25,"lr":0.005})}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--dataset",required=True,choices=DATASETS)
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--output",type=Path,default=Path("results/neural_robustness"))
    args=parser.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    data=load_dataset(args.dataset,args.data)
    x,y=data.x.numpy(),data.y.numpy()
    a=adjacency(data.edge_index.numpy(),len(y))
    g,s=operators(a)
    xt=torch.from_numpy(x)
    methods={"MLP":(None,None),"GCN":(torch.from_numpy(g@x),torch_sparse(g)),
             "GraphSAGE":(torch.from_numpy(s@x),torch_sparse(s))}
    out=args.output/args.dataset; out.mkdir(parents=True,exist_ok=True)
    for seed in SPLITS[:3]:
        masks=low_label_masks(y,seed,20)
        for m,(prop,op) in methods.items():
            for profile,(model_seed,config) in PROFILES.items():
                path=out/f"{seed}_{m}_{profile}.json"
                if path.exists() and path.with_suffix(".npz").exists():
                    continue
                t=time.perf_counter()
                pred,info=neural_predict(m,xt,prop,op,y,masks,model_seed,config)
                row=dict(dataset=args.dataset,split_seed=seed,model=m,profile=profile,model_seed=model_seed,
                         labels_per_class=20,configuration=config,mask_hash=mask_hash(masks),
                         **metrics(y[masks[2]],pred,np.unique(y[y>=0])),**info,elapsed_seconds=time.perf_counter()-t)
                np.savez_compressed(path.with_suffix(".npz"),train=np.flatnonzero(masks[0]),val=np.flatnonzero(masks[1]),
                                    test=np.flatnonzero(masks[2]),truth=y[masks[2]],prediction=pred)
                path.write_text(json.dumps(row,indent=2))
                print("DONE",args.dataset,seed,m,profile,round(row["macro_f1"],4),flush=True)
    print("COMPLETE",args.dataset,flush=True)
if __name__=="__main__":
    main()
