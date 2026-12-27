"""Fresh, preregistered V5 graph records; never fit on validation/test labels."""
from __future__ import annotations
import argparse,gzip,json,itertools,time,resource,hashlib
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from benchmark.diagnostic_v4 import REP, splits, operator, fit_rep, rewired, synthetic, adjacency
from benchmark.diagnostic_v5 import feature_measures,label_measure,uniform_edges,heterogeneous
from scripts.run_v4 import DATASETS,load_graph
NAMED=DATASETS+("Amazon-Computers","Coauthor-CS")
NEW_FILES={"Amazon-Computers":"amazon_electronics_computers.npz","Coauthor-CS":"ms_academic_cs.npz"}
SYN_CELLS=list(itertools.product((.1,1/3,.8),(.3,2.),(6,18)))


def load_named(name,data,extra,new):
    if name in DATASETS:return load_graph(name,data,extra)
    with np.load(new/NEW_FILES[name],allow_pickle=False) as f:
        mat=lambda k:sp.csr_matrix((f[k+"_data"],f[k+"_indices"],f[k+"_indptr"]),shape=tuple(f[k+"_shape"]))
        a=mat("adj"); r,c=a.nonzero()
        return mat("attr").toarray().astype(np.float32,copy=False),f["labels"].astype(np.int64),adjacency(np.column_stack((r,c)),len(f["labels"]))


def generated(cell,j):
    h,s,d=SYN_CELLS[cell]; seed=12000+cell*32+j
    gen="plain" if j<16 else "heterogeneous"
    x,y,a=(synthetic if gen=="plain" else heterogeneous)(h,s,d,seed)
    name=f"synthetic-{cell:02d}-{j:02d}"
    return name,x,y,a,dict(cell=cell,replicate=j,h=h,signal=s,degree=d,seed=seed,generator=gen)


def save(dest,record):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8") as f:json.dump(record,f,separators=(",",":"),allow_nan=False)
    tmp.replace(dest)


def read(path):
    with gzip.open(path,"rt",encoding="utf8") as f:return json.load(f)


def run_graph(name,x,y,a,out,meta=None):
    dest=out/(name+".json.gz")
    if dest.exists():return
    start=time.monotonic()
    cls=np.unique(y[y>=0])
    ntv,nsv=feature_measures(a,x)
    cases=[]
    seeds=(22000+meta["seed"],) if meta else range(4201,4207)
    for seed in seeds:
        for (t,v),mask in splits(y,seed,300 if meta else 500).items():
            tr,va,te=mask; ids=np.r_[tr,va]; label_nsv,observed_edges=label_measure(a,ids,y[ids])
            cases.append(dict(split=seed,train_per_class=t,val_per_class=v,train=tr.tolist(),val=va.tolist(),test=te.tolist(),
                              val_truth=y[va].tolist(),test_truth=y[te].tolist(),label_nsv=label_nsv,
                              observed_edges=observed_edges,orig={},degree_null=[],uniform_null=[]))
    def apply(b,kind):
        op=operator(b)
        one=op@x; two=op@one
        parts={"Raw":[x],"Hop1":[one],"Hop2":[two],"Concat":[x,one,two]}
        for c in cases:
            masks=tuple(np.asarray(c[k]) for k in ("train","val","test"))
            for k in (REP if kind=="orig" else ("Hop2",)):
                ft=time.monotonic()
                model=fit_rep(parts[k],y,masks,cls)
                model["fit_seconds"]=time.monotonic()-ft
                if kind=="orig":c["orig"][k]=model
                else:c[kind].append(model)
    apply(a,"orig")
    controls=[]
    for kind,ss,fun in [("degree_null",range(8301,8305 if meta else 8309),rewired),("uniform_null",(8401,8402),uniform_edges)]:
        for s in ss:
            st=time.monotonic(); b,info=fun(a,s)
            info["kind"]=kind
            info["construction_seconds"]=time.monotonic()-st
            controls.append(info); apply(b,kind)
            print(name,kind,s,flush=True)
    r,c=a.nonzero(); valid=(y[r]>=0)&(y[c]>=0)
    result=dict(name=name,synthetic=meta,nodes=len(y),edges=int(a.nnz//2),features=x.shape[1],classes=cls.tolist(),
                feature_ntv=ntv,feature_nsv=nsv,homophily=float(np.mean(y[r[valid]]==y[c[valid]])),
                degree_mean=float(np.diff(a.indptr).mean()),degree_sd=float(np.diff(a.indptr).std()),
                controls=controls,cases=cases,wall_seconds=time.monotonic()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(dest,result);print("DONE",name,len(cases),round(result["wall_seconds"],2),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,type=Path);p.add_argument("--extra",type=Path,default=Path("data-extra"))
    p.add_argument("--new",type=Path,default=Path("data-extra-v5"));p.add_argument("--out",type=Path,default=Path("results/v5"))
    p.add_argument("--dataset",choices=NAMED);p.add_argument("--shard",type=int,choices=range(8))
    args=p.parse_args()
    if args.dataset:run_graph(args.dataset,*load_named(args.dataset,args.data,args.extra,args.new),args.out)
    elif args.shard is not None:
        for cell in range(len(SYN_CELLS)):
            for j in range(args.shard,24,8):
                name,x,y,a,meta=generated(cell,j)
                run_graph(name,x,y,a,args.out,meta)
    else:p.error("Provide --dataset or --shard")
if __name__=="__main__":main()
