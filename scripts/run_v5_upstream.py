"""Invoke pinned upstream model classes under one matched training protocol."""
import argparse,copy,hashlib,importlib,sys,time,resource,fcntl
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from benchmark.diagnostic_v4 import splits,rewired,f1
from benchmark.mlp_v5 import fast_f1
from scripts.run_v5 import load_named,save
MODELS=("GPR-GNN","SGFormer")
GRAPHS=("Cora","CiteSeer","Roman-empire","Amazon-ratings")
PROFILES=((32,.25,.005),(64,.5,.01),(64,.5,.002))
BLOBS={"GNN_models.py":"b6479376202860876c491037c9dc5458a877a122","ours.py":"f7cc50c998778c9641d16498d37bff68923569ed","models.py":"b1034b7e3fc36917a077377e880e51787ff081f6"}


def imports(path):
    for fname,sha in BLOBS.items():
        b=(path/fname).read_bytes()
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==sha,fname
    sys.path.insert(0,str(path.resolve()))
    return importlib.import_module("GNN_models"),importlib.import_module("ours"),importlib.import_module("models")


def fit(name,up,x,e,y,mask,cls):
    tr,va,te=mask; y_index=np.searchsorted(cls,y); yv=y_index[va]
    x=torch.from_numpy(x);e=torch.tensor(e,dtype=torch.long)
    yt=torch.as_tensor(y_index,dtype=torch.long); nclasses=len(cls)
    datum=NS(x=x,edge_index=e,graph={"node_feat":x,"edge_index":e})
    candidates=[];best=None; start=time.monotonic()
    for h,d,lr in PROFILES:
        torch.manual_seed(42); np.random.seed(42)
        if name=="GPR-GNN":
            model=up[0].GPRGNN(NS(num_features=x.shape[1],num_classes=nclasses),
                NS(hidden=h,ppnp="GPR_prop",K=10,alpha=.1,Init="PPR",Gamma=None,dprate=0.,dropout=d))
        else:
            gnn=up[2].GCN(x.shape[1],h,h,num_layers=2,dropout=d,use_bn=True)
            model=up[1].SGFormer(x.shape[1],h,nclasses,num_layers=1,num_heads=1,alpha=.5,dropout=d,use_bn=True,use_residual=True,use_weight=True,use_graph=True,graph_weight=.5,gnn=gnn,aggregate="add")
        opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.0005)
        def loss(logits,labels):return nn.functional.nll_loss(logits,labels) if name=="GPR-GNN" else nn.functional.cross_entropy(logits,labels)
        key=(-1.,-float("inf"));stale=0;winner=None;best_ep=0
        for ep in range(1,101):
            model.train();opt.zero_grad();z=model(datum);l=loss(z[tr],yt[tr])
            if not torch.isfinite(l):raise RuntimeError(f"nonfinite {name} at epoch {ep}")
            l.backward();opt.step()
            model.eval()
            with torch.no_grad():
                z=model(datum); v=z[va];pred=v.argmax(1).numpy();ce=float(loss(v,yt[va]));score=fast_f1(yv,pred,nclasses)
            if (score,-ce)>key:key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_ep=ep;stale=0
            else:stale+=1
            if stale>=20:break
        info=dict(hidden=h,dropout=d,lr=lr,val_f1=key[0],val_ce=-key[1],epoch=best_ep,epochs=ep,params=sum(p.numel() for p in model.parameters()))
        candidates.append(info)
        if best is None or key>best[0]:
            model.load_state_dict(winner);model.eval()
            with torch.no_grad():
                z=model(datum);pv=z[va].argmax(1).numpy();pe=z[te].argmax(1).numpy()
            best=key,info,pv,pe
    key,info,pv,pe=best
    return dict(chosen=info,val_f1=key[0],test_f1=f1(y[te],cls[pe],cls),accuracy=float(np.mean(cls[pe]==y[te])),
                val_pred=cls[pv].tolist(),test_pred=cls[pe].tolist(),candidates=candidates,fit_seconds=time.monotonic()-start)


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v5"));p.add_argument("--upstream",type=Path,default=Path("upstream-v5"));p.add_argument("--out",type=Path,default=Path("results/v5_upstream"));p.add_argument("--dataset",choices=GRAPHS,required=True);p.add_argument("--model",choices=MODELS,required=True)
    a=p.parse_args();dest=a.out/(a.dataset+"-"+a.model+".json.gz")
    dest.parent.mkdir(parents=True,exist_ok=True)
    lock=dest.with_suffix(".lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX)
    if dest.exists():return
    up=imports(a.upstream); x,y,g=load_named(a.dataset,a.data,a.extra,a.new);cls=np.unique(y[y>=0]); b,_=rewired(g,8301)
    records=[];start=time.monotonic()
    for seed in (4201,4202):
        mask=splits(y,seed,500)[(20,10)];tr,va,te=mask
        for kind,edge in [("original",np.vstack(g.nonzero())),("degree-null",np.vstack(b.nonzero())),("identity",np.empty((2,0),dtype=np.int64))]:
            record=fit(a.model,up,x,edge,y,mask,cls)
            records.append(dict(dataset=a.dataset,model=a.model,condition=kind,split=seed,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),**record))
            print(a.dataset,a.model,seed,kind,record["test_f1"],flush=True)
    save(dest,dict(dataset=a.dataset,model=a.model,records=records,wall_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
if __name__=="__main__":main()
