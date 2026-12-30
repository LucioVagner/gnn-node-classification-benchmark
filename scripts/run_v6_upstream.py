"""V6 matched official masks with pinned author-code classes."""
import argparse,hashlib,json,sys,time,fcntl
from pathlib import Path
import numpy as np
from benchmark.diagnostic_v4 import rewired
from benchmark.diagnostic_v5 import uniform_edges
from benchmark.upstream_v6 import fit,fit_ignn
from scripts.run_v5_upstream import imports
from scripts.run_v5 import save
from scripts.run_v6_official import load,SMALL

def run(name,model,data,extra,new,up_path,cache,out):
    dest=out/f"{name}-{model}.json.gz"
    if dest.exists():return
    if model=="c-IGNN":
        assert name in ("Texas","Chameleon-filtered")
        for r in json.loads(Path("data_v5_manifest.json").read_text()):
            if r["repo"]=="galogm/IGNN":
                b=(up_path/r["filename"]).read_bytes();assert hashlib.sha256(b).hexdigest()==r["sha256"]
        sys.path.insert(0,str(up_path.resolve()));up=None
    else:up=imports(up_path)
    x,y,g,masks=load(name,data,extra,new);cls=np.unique(y[y>=0])
    records=[dict(split=i,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),records=[]) for i,(tr,va,te) in enumerate(masks)]
    start=time.monotonic()
    def apply(edge,label,s=None,meta=None):
        for case,mask in zip(records,masks):
            if model=="c-IGNN":
                rec=fit_ignn(x,edge,y,mask,cls,f"{name}-{label}-{s}",cache,up_path)
            else:rec=fit(model,up,x,edge,y,mask,cls)
            case["records"].append(dict(condition=label,seed=s,metadata=meta,**rec))
            print(name,model,case["split"],label,s,rec["test_f1"],flush=True)
    apply(np.empty((2,0),np.int64),"raw");apply(np.vstack(g.nonzero()),"original")
    for fun,label,s0 in [(rewired,"degree",9301),(uniform_edges,"uniform",9401)]:
        for s in range(s0,s0+2):
            b,info=fun(g,s);apply(np.vstack(b.nonzero()),label,s,info)
    save(dest,dict(dataset=name,model=model,classes=cls.tolist(),nodes=len(y),edges=int(g.nnz//2),features=x.shape[1],cases=records,wall_seconds=time.monotonic()-start))
    print("DONE",name,model,time.monotonic()-start,flush=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v6"));p.add_argument("--upstream",type=Path,default=Path("upstream-v5"));p.add_argument("--cache",type=Path,default=Path("cache-v6-ignn"));p.add_argument("--out",type=Path,default=Path("results/v6_author"));p.add_argument("--dataset",choices=SMALL,required=True);p.add_argument("--model",choices=("GPR-GNN","SGFormer","c-IGNN"),required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    with (a.out/f"{a.dataset}-{a.model}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(a.dataset,a.model,a.data,a.extra,a.new,a.upstream,a.cache,a.out)
if __name__=="__main__":main()
