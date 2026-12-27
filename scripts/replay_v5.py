"""Independent replay of two prospective fixtures; ignore only measurements of resources."""
import argparse,tempfile,math
from pathlib import Path
from scripts.run_v5 import generated,run_graph,read
TIMINGS={"fit_seconds","wall_seconds","peak_rss_kib","construction_seconds"}
def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items() if k not in TIMINGS}
    if isinstance(v,list):return [clean(x) for x in v]
    return v
def equivalent(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    return a==b
def main():
    p=argparse.ArgumentParser();p.add_argument("--records",type=Path,default=Path("results/v5"));p.add_argument("--tolerant-floats",action="store_true");a=p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        for j in (0,16):
            name,x,y,g,meta=generated(0,j);dest=Path(d)
            run_graph(name,x,y,g,dest,meta)
            actual=clean(read(dest/(name+".json.gz")));expected=clean(read(a.records/(name+".json.gz")))
            assert (equivalent(actual,expected) if a.tolerant_floats else actual==expected),name
            print("non-timing decoded equality (float tolerance 1e-12)" if a.tolerant_floats else "exact non-timing decoded equality",name)
if __name__=="__main__":main()
