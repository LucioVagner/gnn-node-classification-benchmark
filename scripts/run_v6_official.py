"""Matched official-mask classifiers and edges for V6."""
from __future__ import annotations
import argparse,time,resource
from pathlib import Path
import numpy as np
from benchmark.diagnostic_v4 import adjacency,operator,rewired,fit_rep
from benchmark.diagnostic_v5 import uniform_edges
from benchmark.mlp_v5 import fit_mlp
from scripts.run_v5 import load_named,save
from scripts.run_v5_mlp import official_masks

GRAPHS=("Cora","CiteSeer","PubMed","Roman-empire","Minesweeper","Actor","Texas","Chameleon-filtered")
SMALL=("Cora","CiteSeer","Actor","Texas","Chameleon-filtered")

def load_new(name,root):
    if name=="Chameleon-filtered":
        with np.load(root/"chameleon_filtered.npz",allow_pickle=False) as f:
            x=f["node_features"];y=f["node_labels"];g=adjacency(f["edges"],len(y))
            masks=[tuple(np.flatnonzero(f[k+"_masks"][j]) for k in ("train","val","test")) for j in range(3)]
        return x,y,g,masks
    stem="film" if name=="Actor" else "texas"
    rows=[l.split("\t") for l in (root/(stem+"_nodes.txt")).read_text().splitlines()[1:] if l]
    n=len(rows);ids=np.array([int(r[0]) for r in rows]);assert sorted(ids.tolist())==list(range(n))
    y=np.empty(n,dtype=np.int64);y[ids]=[int(r[2]) for r in rows]
    if stem=="film":
        feat=[list(map(int,r[1].split(","))) if r[1] else [] for r in rows]
        x=np.zeros((n,max(max(v) for v in feat if v)+1),np.float32)
        for i,v in zip(ids,feat):x[i,v]=1.
    else:
        x=np.empty((n,len(rows[0][1].split(","))),np.float32)
        x[ids]=np.array([list(map(float,r[1].split(","))) for r in rows],np.float32)
    edges=np.loadtxt(root/(stem+"_edges.txt"),delimiter="\t",skiprows=1,dtype=np.int64)
    masks=[]
    for j in range(3):
        with np.load(root/f"{stem}_split{j}.npz",allow_pickle=False) as f:
            masks.append(tuple(np.flatnonzero(f[k+"_mask"]) for k in ("train","val","test")))
    return x,y,adjacency(edges,n),masks

def load(name,data,extra,new):
    if name in ("Actor","Texas","Chameleon-filtered"):x,y,g,masks=load_new(name,new)
    else:
        x,y,g=load_named(name,data,extra,Path("data-extra-v5"))
        masks=[m for _,m in official_masks(name,y,data,extra)]
    cls=np.unique(y[y>=0])
    n=len(y)
    for m in masks:
        tr,va,te=m
        assert all(len(z)>0 and len(z)==len(set(z)) and min(z)>=0 and max(z)<n for z in m)
        assert not (set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
        assert all((y[z]>=0).all() for z in m)
        assert len(np.unique(y[tr]))>=2,(name,np.unique(y[tr]),cls)
    assert len(masks)==(1 if name in GRAPHS[:3] else 3)
    return x,y,g,masks

def run(name,model,data,extra,new,out):
    path=out/f"{name}-{model}.json.gz"
    if path.exists():return
    if model=="MLP":assert name in SMALL
    x,y,g,masks=load(name,data,extra,new);cls=np.unique(y[y>=0]);fit=fit_rep if model=="LR" else fit_mlp
    records=[dict(split=i,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),records=[]) for i,(tr,va,te) in enumerate(masks)]
    start=time.monotonic()
    def fit_(parts,c,s=None,info=None):
        for m,r in zip(masks,records):
            st=time.monotonic();v=fit(parts,y,m,cls)
            v["fit_seconds"]=time.monotonic()-st
            r["records"].append(dict(condition=c,seed=s,metadata=info,**v))
        print(name,model,c,s,flush=True)
    P=operator(g);p1=P@x;p2=P@p1
    fit_([x],"raw");fit_([p2],"original");fit_([x,p1,p2],"concat");del p1,p2
    nnull=12 if model=="LR" else 2
    for fun,label,startseed in [(rewired,"degree",9301),(uniform_edges,"uniform",9401)]:
        for s in range(startseed,startseed+nnull):
            b,info=fun(g,s);P=operator(b);fit_([P@(P@x)],label,s,info)
    save(path,dict(dataset=name,model=model,nodes=len(y),edges=int(g.nnz//2),features=x.shape[1],classes=cls.tolist(),cases=records,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("DONE",name,model,time.monotonic()-start,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v6"));p.add_argument("--out",type=Path,default=Path("results/v6_official"));p.add_argument("--dataset",choices=GRAPHS,required=True);p.add_argument("--model",choices=("LR","MLP"),required=True);a=p.parse_args();run(a.dataset,a.model,a.data,a.extra,a.new,a.out)
if __name__=="__main__":main()
