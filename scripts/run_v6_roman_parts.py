"""Independent condition-level jobs for expensive Roman-empire LR; same V6 protocol."""
import argparse,time,resource
from pathlib import Path
import numpy as np
from benchmark.diagnostic_v4 import operator,rewired,fit_rep
from benchmark.diagnostic_v5 import uniform_edges
from scripts.run_v5 import read,save
from scripts.run_v6_official import load
PARTS=[("raw",None),("original",None),("concat",None)]+[("degree",s) for s in range(9301,9313)]+[("uniform",s) for s in range(9401,9413)]
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v6"));p.add_argument("--parts",type=Path,default=Path("results/v6_roman_parts"));p.add_argument("--out",type=Path,default=Path("results/v6_official"));p.add_argument("--part",type=int,choices=range(27));p.add_argument("--merge",action="store_true");a=p.parse_args()
    if a.merge:
        paths=[a.parts/f"{i:02d}.json.gz" for i in range(27)]
        records=[read(x) for x in paths];base=records[0]
        for current,expected in zip(records,PARTS):
            assert current["condition"]==expected[0] and current["seed"]==expected[1]
            assert all(current[k]==base[k] for k in ("dataset","model","classes","nodes","edges","features"))
        masks=[]
        for j,c in enumerate(base["cases"]):
            row={k:v for k,v in c.items() if k!="record"}
            vals=[]
            for r in records:
                b=r["cases"][j]
                assert {k:v for k,v in b.items() if k!="record"}==row
                vals.append(b["record"])
            row["records"]=vals;masks.append(row)
        result={k:base[k] for k in ("dataset","model","classes","nodes","edges","features")}
        # Sum independent worker durations, not elapsed calendar latency.
        result.update(cases=masks,wall_seconds=sum(r["wall_seconds"] for r in records),peak_rss_kib=max(r["peak_rss_kib"] for r in records),execution="condition-parallel; summed worker wall times")
        save(a.out/"Roman-empire-LR.json.gz",result);print("merged 27 independent conditions");return
    if a.part is None:p.error("--part or --merge")
    dst=a.parts/f"{a.part:02d}.json.gz"
    if dst.exists():return
    st=time.monotonic();cond,s=PARTS[a.part];x,y,g,masks=load("Roman-empire",a.data,a.extra,a.new);cls=np.unique(y[y>=0]);info=None
    if cond=="raw":parts=[x]
    else:
        if cond=="degree":b,info=rewired(g,s)
        elif cond=="uniform":b,info=uniform_edges(g,s)
        else:b=g
        P=operator(b);one=P@x;two=P@one;parts=[x,one,two] if cond=="concat" else [two]
    rec=[]
    for j,(tr,va,te) in enumerate(masks):
        start=time.monotonic();v=fit_rep(parts,y,(tr,va,te),cls);v["fit_seconds"]=time.monotonic()-start
        rec.append(dict(split=j,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),record=dict(condition=cond,seed=s,metadata=info,**v)))
    save(dst,dict(dataset="Roman-empire",model="LR",nodes=len(y),edges=int(g.nnz//2),features=x.shape[1],classes=cls.tolist(),condition=cond,seed=s,cases=rec,wall_seconds=time.monotonic()-st,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    print("DONE",a.part,cond,s,time.monotonic()-st)
if __name__=="__main__":main()
