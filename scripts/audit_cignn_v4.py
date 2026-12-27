"""Diagnose the V3 collapse and perform a new matched-budget sensitivity experiment."""
from pathlib import Path
import argparse, copy, json, gzip, itertools
import numpy as np
import torch
from torch.nn import functional as F
from benchmark.diagnostic_v4 import adjacency, operator, rewired, splits
from benchmark.data import load_dataset
from benchmark.modern import construct
from benchmark.models import set_seed
from scripts.run_study import EncodedGraph
PROFILES=((32,0.,.001),(32,.25,.005),(32,.5,.01),(64,0.,.005),(64,.25,.01),(64,.5,.001))

def fast_f1(y,p,n):
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    den=cm.sum(0)+cm.sum(1); return float(np.divide(2*cm.diagonal(),den,out=np.zeros(n,dtype=float),where=den>0).mean())

def collapse_audit(root):
    rows=[]
    for f in sorted((root/"modern/Amazon-ratings").glob("*c-IGNN_original.npz")):
        with np.load(f) as z,np.load(str(f).replace("_original","_rewired")) as w:
            j=json.loads(f.with_suffix(".json").read_text()); k=json.loads(Path(str(f).replace("_original","_rewired")).with_suffix(".json").read_text())
            rows.append(dict(split=int(f.name.split("_")[0]),pred_counts=np.bincount(z["prediction"],minlength=5).tolist(),
                             true_counts=np.bincount(z["truth"],minlength=5).tolist(),
                             identical_rewired=bool(np.array_equal(z["prediction"],w["prediction"])),
                             best_epochs_original=[r["best_epoch"] for r in j["candidates"]],
                             best_epochs_rewired=[r["best_epoch"] for r in k["candidates"]],
                             macro_f1=j["macro_f1"]))
    assert len(rows)==5
    return rows

def run(args):
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    d=load_dataset("Amazon-ratings",args.data);x=d.x.float();y=d.y.numpy();yt=d.y.long()
    a=adjacency(d.edge_index.numpy().T,len(y)); b,_=rewired(a,7301)
    def hops(a):
        p=operator(a); hs=[x]
        for _ in range(3):hs.append(torch.from_numpy(p@hs[-1].numpy()))
        return hs
    conditions={"MLP":None,"c-IGNN-original":hops(a),"c-IGNN-identity":[x]*4,"c-IGNN-rewired":hops(b)}
    rows=[]
    for split,seed,(name,hs) in itertools.product(range(4101,4104),(42,43),conditions.items()):
        tr,va,te=splits(y,split,500)[(20,10)]; ids=[torch.as_tensor(i) for i in (tr,va,te)]
        all_candidates=[];best=None
        for width,drop,lr in PROFILES:
            set_seed(seed)
            if name=="MLP":
                model=EncodedGraph("MLP",x.shape[1],5,width,drop)
                pred=lambda i:model(x[i])
            else:
                model=construct("c-IGNN",x.shape[1],5,dict(hidden=width,dropout=drop))
                pred=lambda i:model(x,None,hs,i)
            opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.0005)
            winner=None; state=None
            for epoch in range(1,151):
                model.train();opt.zero_grad();loss=F.cross_entropy(pred(ids[0]),yt[ids[0]]);loss.backward();opt.step()
                model.eval()
                with torch.no_grad():
                    logits=pred(ids[1]);vl=float(F.cross_entropy(logits,yt[ids[1]]));pv=logits.argmax(1).numpy()
                score=fast_f1(y[va],pv,5)
                key=(score,-vl)
                if epoch>=5 and (winner is None or key>winner):
                    winner=key;state=copy.deepcopy(model.state_dict());be=epoch;valpred=pv.copy()
                if winner is not None and epoch-be>=30:break
            assert state is not None
            row=dict(width=width,dropout=drop,lr=lr,best_epoch=be,epochs=epoch,val_f1=winner[0],val_ce=-winner[1],params=sum(p.numel() for p in model.parameters()))
            all_candidates.append(row)
            if best is None or winner>best[0]:
                best=(winner,row,model,state,valpred)
        _,chosen,model,state,pv=best
        model.load_state_dict(state);model.eval()
        with torch.no_grad():
            pt=(model(x[ids[2]]) if name=="MLP" else model(x,None,hs,ids[2])).argmax(1).numpy()
        row=dict(split=split,seed=seed,condition=name,chosen=chosen,candidates=all_candidates,train=tr.tolist(),val=va.tolist(),test=te.tolist(),
                 val_truth=y[va].tolist(),test_truth=y[te].tolist(),val_pred=pv.tolist(),test_pred=pt.tolist(),
                 test_f1=fast_f1(y[te],pt,5),accuracy=float(np.mean(y[te]==pt)),
                 prediction_counts=np.bincount(pt,minlength=5).tolist())
        rows.append(row);print("DONE",split,seed,name,round(row["test_f1"],4),row["prediction_counts"],flush=True)
    out=args.results/"v4_cignn_audit.json.gz"
    with gzip.open(out,"wt") as f:json.dump(dict(v3=collapse_audit(args.results),new=rows),f,separators=(",",":"))
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--results",type=Path,default=Path("results"));run(p.parse_args())
if __name__=="__main__":main()
