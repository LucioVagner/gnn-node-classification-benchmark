"""Run the V4 locked protocol, keeping exact selected predictions and masks."""
import argparse, gzip, json, hashlib, itertools, time
from pathlib import Path
import numpy as np
from benchmark.diagnostic_v4 import *
from benchmark.data import load_dataset
DATASETS=("Cora","CiteSeer","PubMed","Roman-empire","Amazon-ratings","Minesweeper","Tolokers","Questions")

def load_graph(name, data, extra):
    if name in DATASETS[:5]:
        d=load_dataset(name,data); return d.x.numpy().astype(np.float32),d.y.numpy(),adjacency(d.edge_index.numpy().T,len(d.y))
    with np.load(extra/f"{name.lower()}.npz") as d:
        x=d["node_features"].astype(np.float32);y=d["node_labels"].astype(np.int64)
        return x,y,adjacency(d["edges"],len(y))

def run_graph(name, x, y, a, output, synth_meta=None):
    dest=output/f"{name}.json.gz"
    if dest.exists(): return
    start=time.monotonic(); classes=np.unique(y[y>=0])
    seeds=(5101+synth_meta["seed"],) if synth_meta else tuple(range(4101,4111))
    cases=[]
    for seed in seeds:
        for (t,v),m in splits(y,seed,300 if synth_meta else 500).items():
            tr,va,te=m
            cases.append(dict(split=seed,train_per_class=t,val_per_class=v,train=tr.tolist(),val=va.tolist(),test=te.tolist(),
                              val_truth=y[va].tolist(),test_truth=y[te].tolist(),orig={},null=[]))
    def apply_graph(b, original):
        p=operator(b); one=p@x; two=p@one
        parts={"Raw":[x],"Hop1":[one],"Hop2":[two],"Concat":[x,one,two]}
        for c in cases:
            masks=tuple(np.asarray(c[k]) for k in ("train","val","test"))
            vals={k:fit_rep(parts[k],y,masks,classes) for k in (REP if original else REP[1:])}
            if original: c["orig"]=vals
            else: c["null"].append(vals)
    apply_graph(a,True); metadata=[]
    for s in NULL_SYN if synth_meta else NULL_REAL:
        b, info=rewired(a,s); metadata.append(info); apply_graph(b,False)
        print("NULL", name,s,round(info["edge_overlap"],4),flush=True)
    for c in cases:
        c["selection"]=select(c["orig"],c["null"])
        yv=np.asarray(c["val_truth"]);yt=np.asarray(c["test_truth"])
        constant=int(classes[np.argmax([np.sum(yv==cl) for cl in classes])])
        c["constant"]={"class":constant,"test_f1":f1(yt,np.full(len(yt),constant),classes)}
    r,k=a.nonzero(); valid=(y[r]>=0)&(y[k]>=0)
    graph={"dataset":name,"synthetic":synth_meta,"nodes":len(y),"edges":a.nnz//2,
           "features":x.shape[1],"classes":classes.tolist(),"homophily":float(np.mean(y[r[valid]]==y[k[valid]])),
           "null_metadata":metadata,"cases":cases}
    output.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp"); 
    with gzip.open(tmp,"wt",encoding="utf8") as f: json.dump(graph,f,separators=(",",":"))
    tmp.replace(dest);print("FINISHED",name,len(cases),round(time.monotonic()-start,1),flush=True)

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument("--data",type=Path,required=True)
    pa.add_argument("--extra",type=Path,default=Path("data-extra"))
    pa.add_argument("--output",type=Path,default=Path("results/v4"))
    pa.add_argument("--dataset",choices=DATASETS)
    pa.add_argument("--synthetic-shard",type=int,choices=range(4))
    args=pa.parse_args()
    if args.dataset:
        x,y,a=load_graph(args.dataset,args.data,args.extra);run_graph(args.dataset,x,y,a,args.output)
    elif args.synthetic_shard is not None:
        for i,(h,s,d) in enumerate(itertools.product((.1,1/3,.8),(.3,2.),(6,18))):
            j=args.synthetic_shard;seed=9000+i*4+j
            x,y,a=synthetic(h,s,d,seed)
            run_graph(f"synthetic-{i:02d}-{j}",x,y,a,args.output,dict(h=h,signal=s,degree=d,seed=seed))
    else: pa.error("Specify dataset or synthetic-shard")
if __name__=="__main__":main()
