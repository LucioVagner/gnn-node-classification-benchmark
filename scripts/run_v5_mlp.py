"""Matched MLP and official split checks for the V5 protocol."""
import argparse,resource,time,fcntl
from pathlib import Path
import numpy as np
from benchmark.diagnostic_v4 import operator,splits,rewired,fit_rep
from benchmark.mlp_v5 import fit_mlp
from benchmark.data import load_dataset
from scripts.run_v5 import NAMED,DATASETS,load_named,generated,save


def official_masks(name,y,data,extra):
    if name in DATASETS[:5]:
        g=load_dataset(name,data)
        masks=[getattr(g,p+"_mask").numpy() for p in ("train","val","test")]
        if name in DATASETS[:3]:
            masks=[m[:,None] for m in masks]
        else:
            masks=[m[:,:3] for m in masks]
        for i in range(masks[0].shape[1]):
            yield i,tuple(np.flatnonzero(m[:,i]&(y>=0)) for m in masks)
    else:
        with np.load(extra/(name.lower()+".npz")) as f:
            for i in range(3):
                yield i,tuple(np.flatnonzero(f[p+"_masks"][i] & (y>=0)) for p in ("train","val","test"))


def run(name,x,y,a,out,data,extra,meta=None,official=True):
    dest=out/(name+".json.gz")
    if dest.exists():return
    st=time.monotonic();cls=np.unique(y[y>=0])
    cases=[]
    for seed in ([22000+meta["seed"]] if meta else range(4201,4204)):
        for (t,v),mask in splits(y,seed,300 if meta else 500).items():
            tr,va,te=mask
            cases.append(dict(protocol="scarce",split=seed,train_per_class=t,val_per_class=v,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),orig={},degree_null=[]))
    if official and name in DATASETS:
        for i,mask in official_masks(name,y,data,extra):
            tr,va,te=mask
            assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
            assert np.array_equal(np.unique(y[tr]),cls)
            cases.append(dict(protocol="official",split=i,train_per_class=None,val_per_class=None,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),orig={},lr={},degree_null=[]))
    p=operator(a);one=p@x;two=p@one
    for c in cases:
        masks=tuple(np.asarray(c[k]) for k in ("train","val","test"))
        for k,parts in {"Raw":[x],"Hop2":[two],"Concat":[x,one,two]}.items():
            c["orig"][k]=fit_mlp(parts,y,masks,cls)
            if c["protocol"]=="official":c["lr"][k]=fit_rep(parts,y,masks,cls)
        print(name,c["protocol"],c["split"],c["train_per_class"],flush=True)
    del one,two
    for seed in (8301,8302):
        b,_=rewired(a,seed);p=operator(b);two=p@(p@x)
        for c in cases:
            if c["protocol"]=="scarce":
                masks=tuple(np.asarray(c[k]) for k in ("train","val","test"))
                c["degree_null"].append(fit_mlp([two],y,masks,cls))
    save(dest,dict(name=name,synthetic=meta,cases=cases,classes=cls.tolist(),wall_seconds=time.monotonic()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("DONE",name,len(cases),round(time.monotonic()-st,2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v5"));p.add_argument("--out",type=Path,default=Path("results/v5_neural"))
    p.add_argument("--dataset",choices=NAMED);p.add_argument("--shard",type=int,choices=range(4))
    a=p.parse_args()
    if a.dataset:
        a.out.mkdir(parents=True,exist_ok=True)
        with (a.out/(a.dataset+".lock")).open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (a.out/(a.dataset+".json.gz")).exists():run(a.dataset,*load_named(a.dataset,a.data,a.extra,a.new),a.out,a.data,a.extra)
    elif a.shard is not None:
        for cell in range(a.shard,12,4):
            for j in (0,16):
                name,x,y,b,meta=generated(cell,j);run(name,x,y,b,a.out,a.data,a.extra,meta)
    else:p.error("Specify dataset or shard")
if __name__=="__main__":main()
