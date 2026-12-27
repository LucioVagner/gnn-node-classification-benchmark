"""Execute the actual author c-IGNN model/fast aggregation and classifier."""
import argparse,copy,hashlib,json,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch_sparse import SparseTensor
from benchmark.diagnostic_v4 import splits,rewired,f1
from benchmark.mlp_v5 import fast_f1
from scripts.run_v5 import load_named,save
from scripts.run_v5_upstream import PROFILES


def fit(x,edge,y,mask,cls,kind,cache,up):
    from ignn.models import IGNN
    from ignn.configs import INConf
    tr,va,te=mask;yt=torch.as_tensor(np.searchsorted(cls,y),dtype=torch.long)
    x=torch.from_numpy(x);yv=yt[va].numpy()
    e=SparseTensor(row=torch.from_numpy(edge[0]).long(),col=torch.from_numpy(edge[1]).long(),sparse_sizes=(len(x),len(x)))
    cfg=INConf(name="Amazon-ratings-"+kind,n_hops=3,add_self_loop=True,remove_self_loop=False,symm_norm=True,row_normalized=False,fast=True,save_dir=str(cache.resolve()))
    best=None; candidates=[];start=time.monotonic()
    for h,d,lr in PROFILES:
        torch.manual_seed(42);np.random.seed(42)
        model=IGNN(x.shape[1],h,len(cls),n_epochs=100,lr=lr,l2_coef=.0005,early_stop=20,device=torch.device("cpu"),
           pre_dropout=d,hid_dropout=d,clf_dropout=d,n_hops=3,IN="IN-SN",RN="concat",n_layers=1,
           loss="ce",fast=True,pre_lin=False,norm_type="none",act_type="relu",agg_type="gcn")
        opt=model.optimizer
        def forward():return model.classifier(model(e,x,cfg,torch.device("cpu")))
        key=(-1.,-float("inf"));winner=None;stale=0;best_ep=0
        for ep in range(1,101):
            model.train();opt.zero_grad();z=forward();loss=nn.functional.cross_entropy(z[tr],yt[tr])
            if not torch.isfinite(loss):raise ValueError("nonfinite IGNN loss")
            loss.backward();opt.step();model.eval()
            with torch.no_grad():
                v=forward()[va];score=fast_f1(yv,v.argmax(1).numpy(),len(cls));ce=float(nn.functional.cross_entropy(v,yt[va]))
            if (score,-ce)>key:key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_ep=ep;stale=0
            else:stale+=1
            if stale>=20:break
        info=dict(hidden=h,dropout=d,lr=lr,val_f1=key[0],val_ce=-key[1],epoch=best_ep,epochs=ep,params=sum(p.numel() for p in model.parameters()))
        candidates.append(info)
        if best is None or key>best[0]:
            model.load_state_dict(winner);model.eval()
            with torch.no_grad():
                z=forward();pv=z[va].argmax(1).numpy();pe=z[te].argmax(1).numpy()
            best=key,info,pv,pe
    key,info,pv,pe=best
    return dict(chosen=info,val_f1=key[0],test_f1=f1(y[te],cls[pe],cls),accuracy=float(np.mean(cls[pe]==y[te])),
                val_pred=cls[pv].tolist(),test_pred=cls[pe].tolist(),predicted_class_counts=np.bincount(pe,minlength=len(cls)).tolist(),candidates=candidates,fit_seconds=time.monotonic()-start)


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--upstream",type=Path,default=Path("upstream-v5"));p.add_argument("--out",type=Path,default=Path("results/v5_upstream"));p.add_argument("--cache",type=Path,default=Path("cache-v5-ignn"));a=p.parse_args()
    dest=a.out/"Amazon-ratings-c-IGNN.json.gz"
    if dest.exists():return
    for r in json.loads(Path("data_v5_manifest.json").read_text()):
        if r["repo"]=="galogm/IGNN":
            b=(a.upstream/r["filename"]).read_bytes()
            assert hashlib.sha256(b).hexdigest()==r["sha256"]
    sys.path.insert(0,str(a.upstream.resolve()))
    x,y,g=load_named("Amazon-ratings",a.data,Path("data-extra"),Path("data-extra-v5"));cls=np.unique(y[y>=0]);b,_=rewired(g,8301)
    records=[];start=time.monotonic()
    for seed in (4201,4202):
        mask=splits(y,seed,500)[(20,10)];tr,va,te=mask
        for kind,edge in [("original",np.vstack(g.nonzero())),("degree-null",np.vstack(b.nonzero())),("identity",np.empty((2,0),dtype=np.int64))]:
            rec=fit(x,edge,y,mask,cls,kind,a.cache,a.upstream)
            records.append(dict(dataset="Amazon-ratings",model="c-IGNN",condition=kind,split=seed,train=tr.tolist(),val=va.tolist(),test=te.tolist(),val_truth=y[va].tolist(),test_truth=y[te].tolist(),**rec))
            print("DONE",seed,kind,rec["test_f1"],rec["predicted_class_counts"],flush=True)
    save(dest,dict(dataset="Amazon-ratings",model="c-IGNN",records=records,wall_seconds=time.monotonic()-start))
if __name__=="__main__":main()
