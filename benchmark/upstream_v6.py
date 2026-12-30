"""V6 matched training of upstream GPR-GNN, SGFormer and c-IGNN model classes."""
import copy,time
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from benchmark.diagnostic_v4 import f1
from benchmark.mlp_v5 import fast_f1
PROFILES=((32,.25,.005),(64,.5,.01))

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
        for ep in range(1,81):
            model.train();opt.zero_grad();z=model(datum);l=loss(z[tr],yt[tr])
            if not torch.isfinite(l):raise RuntimeError(f"nonfinite {name} at epoch {ep}")
            l.backward();opt.step()
            model.eval()
            with torch.no_grad():
                z=model(datum); v=z[va];pred=v.argmax(1).numpy();ce=float(loss(v,yt[va]));score=fast_f1(yv,pred,nclasses)
            if (score,-ce)>key:key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_ep=ep;stale=0
            else:stale+=1
            if stale>=12:break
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


def fit_ignn(x,edge,y,mask,cls,kind,cache,up):
    from torch_sparse import SparseTensor
    from ignn.models import IGNN
    from ignn.configs import INConf
    tr,va,te=mask;yt=torch.as_tensor(np.searchsorted(cls,y),dtype=torch.long)
    x=torch.from_numpy(x);yv=yt[va].numpy()
    e=SparseTensor(row=torch.from_numpy(edge[0]).long(),col=torch.from_numpy(edge[1]).long(),sparse_sizes=(len(x),len(x)))
    cfg=INConf(name=kind,n_hops=3,add_self_loop=True,remove_self_loop=False,symm_norm=True,row_normalized=False,fast=True,save_dir=str(cache.resolve()))
    best=None; candidates=[];start=time.monotonic()
    for h,d,lr in PROFILES:
        torch.manual_seed(42);np.random.seed(42)
        model=IGNN(x.shape[1],h,len(cls),n_epochs=80,lr=lr,l2_coef=.0005,early_stop=12,device=torch.device("cpu"),
           pre_dropout=d,hid_dropout=d,clf_dropout=d,n_hops=3,IN="IN-SN",RN="concat",n_layers=1,
           loss="ce",fast=True,pre_lin=False,norm_type="none",act_type="relu",agg_type="gcn")
        opt=model.optimizer
        def forward():return model.classifier(model(e,x,cfg,torch.device("cpu")))
        key=(-1.,-float("inf"));winner=None;stale=0;best_ep=0
        for ep in range(1,81):
            model.train();opt.zero_grad();z=forward();loss=nn.functional.cross_entropy(z[tr],yt[tr])
            if not torch.isfinite(loss):raise ValueError("nonfinite IGNN loss")
            loss.backward();opt.step();model.eval()
            with torch.no_grad():
                v=forward()[va];score=fast_f1(yv,v.argmax(1).numpy(),len(cls));ce=float(nn.functional.cross_entropy(v,yt[va]))
            if (score,-ce)>key:key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_ep=ep;stale=0
            else:stale+=1
            if stale>=12:break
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

