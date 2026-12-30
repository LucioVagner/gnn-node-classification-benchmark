"""Fresh graph-level mechanistic study; no label fitting or classifier tuning."""
import argparse,time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
from benchmark.diagnostic_v4 import synthetic,rewired,operator
from benchmark.diagnostic_v5 import heterogeneous,uniform_edges
from benchmark.mechanism_v6 import conditional,monte_carlo
from scripts.run_v5 import SYN_CELLS,save

def main():
    p=argparse.ArgumentParser();p.add_argument("--shard",type=int,required=True,choices=range(8));p.add_argument("--cell",type=int,choices=range(12));p.add_argument("--out",type=Path,default=Path("results/v6_theory"));a=p.parse_args()
    j=a.shard
    for cell,(h,delta,d) in enumerate(SYN_CELLS):
        if a.cell is not None and cell!=a.cell:continue
        name=f"mechanism-{cell:02d}-{j:02d}";dst=a.out/(name+".json.gz")
        if dst.exists():continue
        seed=31000+cell*16+j;kind="plain" if j<4 else "heterogeneous"
        _,y,g=(synthetic if j<4 else heterogeneous)(h,delta,d,seed)
        rng=np.random.default_rng(41000+seed);noise=rng.normal(size=(len(y),64,3))
        records=[]
        def eval_(W,condition,s=None,info=None):
            p,q,n,m=conditional(W,y,delta)
            mc=monte_carlo(W,y,delta,noise)
            records.append(dict(condition=condition,seed=s,expected_accuracy=float(p.mean()),mc_accuracy=float(mc.mean()),mc_by_draw=mc.tolist(),
                                q_mean=float(q.mean()),effective_n_mean=float(n.mean()),margin_mean=float(m.mean()),min_margin_mean=float(m.min(1).mean()),
                                prob_quantiles=np.quantile(p,[.05,.5,.95]).tolist(),metadata=info))
        eval_(sp.eye(len(y),format="csr"),"raw")
        P=operator(g);eval_((P@P).tocsr(),"original")
        for fun,label,start in ((rewired,"degree",9301),(uniform_edges,"uniform",9401)):
            for s in range(start,start+4):
                b,info=fun(g,s);P=operator(b);eval_((P@P).tocsr(),label,s,info)
        save(dst,dict(name=name,kind=kind,seed=seed,cell=cell,h=h,delta=delta,degree=d,records=records))
        print(name,flush=True)
if __name__=="__main__":main()
