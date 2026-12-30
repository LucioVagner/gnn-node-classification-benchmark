"""Run one V7 graph/model/init seed, on the first published mask."""
import argparse,hashlib,json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
from benchmark.diagnostic_v4 import operator,rewired
from benchmark.diagnostic_v5 import uniform_edges
from benchmark.neural_v7 import SEEDS,fit_v7_mlp,fit_v7_author
from scripts.run_v5_upstream import imports
from scripts.run_v5 import save
from scripts.run_v6_official import load,SMALL

MODELS=("MLP","GPR-GNN","SGFormer","c-IGNN")
PAIRS=tuple((g,m) for g in SMALL for m in MODELS if m!="c-IGNN" or g in ("Texas","Chameleon-filtered"))
def conditions(model):
    return [("raw",None),("original",None)]+([("concat",None)] if model=="MLP" else [])+[(k,s+i) for k,s in (("degree",9301),("uniform",9401)) for i in range(2)]
def edge_hash(g):
    e=np.vstack(g.nonzero()).astype("<i8");return hashlib.sha256(e.tobytes()).hexdigest()
def run(graph,model,seed,data,extra,new,up,cache,out):
    assert (graph,model) in PAIRS and seed in SEEDS
    dest=out/f"{graph}-{model}-{seed}.json.gz"
    if dest.exists():return
    x,y,g,masks=load(graph,data,extra,new);mask=masks[0];tr,va,te=mask;classes=np.unique(y[y>=0]);start=time.monotonic()
    if model=="c-IGNN":
        for r in json.loads(Path("data_v5_manifest.json").read_text()):
            if r["repo"]=="galogm/IGNN":
                b=(up/r["filename"]).read_bytes();assert hashlib.sha256(b).hexdigest()==r["sha256"],r["filename"]
        sys.path.insert(0,str(up.resolve()));loaded=None
        cache=cache/graph/str(seed);cache.mkdir(parents=True,exist_ok=True)
    elif model=="MLP":loaded=None
    else:loaded=imports(up)
    records=[]
    for cond,control_seed in conditions(model):
        meta=None
        if cond=="degree":b,meta=rewired(g,control_seed)
        elif cond=="uniform":b,meta=uniform_edges(g,control_seed)
        else:b=g
        if model=="MLP":
            if cond=="raw":parts=[x]
            else:
                p=operator(b);one=p@x;two=p@one;parts=[x,one,two] if cond=="concat" else [two]
            r=fit_v7_mlp(parts,y,mask,classes,seed)
        else:
            edge=np.empty((2,0),np.int64) if cond=="raw" else np.vstack(b.nonzero())
            r=fit_v7_author(model,loaded,x,edge,y,mask,classes,seed,f"{graph}-{cond}-{control_seed}",cache)
        # Identity is an empty explicit edge input, not an unweighted observed graph.
        h=hashlib.sha256(np.empty((2,0),dtype="<i8").tobytes()).hexdigest() if cond=="raw" else edge_hash(b)
        records.append(dict(condition=cond,control_seed=control_seed,edge_sha256=h,metadata=meta,**r))
        print(graph,model,seed,cond,control_seed,r["expanded"]["test_f1"],flush=True)
    save(dest,dict(dataset=graph,model=model,seed=seed,split=0,classes=classes.tolist(),nodes=len(y),edges=int(g.nnz//2),features=x.shape[1],
        train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),records=records,
        wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,torch_version=torch.__version__,numpy_version=np.__version__))
    print("DONE",graph,model,seed,time.monotonic()-start,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--dataset",choices=SMALL);p.add_argument("--model",choices=MODELS);p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v6"));p.add_argument("--upstream",type=Path,default=Path("upstream-v5"))
    p.add_argument("--cache",type=Path,default=Path("cache-v7-ignn"));p.add_argument("--out",type=Path,default=Path("results/v7_neural"))
    a=p.parse_args()
    if a.dataset is None or a.model is None or a.seed is None:p.error("specify dataset, model and seed")
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    run(a.dataset,a.model,a.seed,a.data,a.extra,a.new,a.upstream,a.cache,a.out)
if __name__=="__main__":main()
