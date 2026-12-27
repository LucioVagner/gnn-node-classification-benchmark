"""Matched validation-selected MLP for fixed feature representations."""
from __future__ import annotations
import time,copy
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from benchmark.diagnostic_v4 import f1
PROFILES=((64,0.,.001,.0005),(64,.5,.01,.0005),(128,.25,.001,.0005),(128,.5,.005,.0005))


def fast_f1(y,p,n):
    cm=np.bincount(y*n+p,minlength=n*n).reshape(n,n)
    den=cm.sum(0)+cm.sum(1)
    return float(np.divide(2*np.diag(cm),den,out=np.zeros(n),where=den!=0).mean())


def fit_mlp(parts,y,masks,classes):
    start=time.monotonic()
    tr,va,te=masks
    z=lambda i:np.column_stack([p[i] for p in parts]) if len(parts)>1 else parts[0][i]
    train=z(tr);sc=StandardScaler().fit(train)
    xt=torch.from_numpy(sc.transform(train).astype(np.float32,copy=False))
    xv=torch.from_numpy(sc.transform(z(va)).astype(np.float32,copy=False))
    xe=torch.from_numpy(sc.transform(z(te)).astype(np.float32,copy=False))
    # Class indices need not be contiguous in source labels.
    yt=np.searchsorted(classes,y[tr]);yv=np.searchsorted(classes,y[va]);ye=np.searchsorted(classes,y[te])
    yt_t=torch.from_numpy(yt);yv_t=torch.from_numpy(yv)
    candidates=[]; best=None
    for h,d,lr,wd in PROFILES:
        torch.manual_seed(42)
        model=nn.Sequential(nn.Linear(xt.shape[1],h),nn.ReLU(),nn.Dropout(d),nn.Linear(h,len(classes)))
        opt=torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
        key=(-1.,-float("inf")); stale=0; winner=None; best_epoch=0
        for ep in range(1,101):
            model.train()
            for ids in torch.randperm(len(xt)).split(256):
                opt.zero_grad(); loss=nn.functional.cross_entropy(model(xt[ids]),yt_t[ids]);loss.backward();opt.step()
            model.eval()
            with torch.no_grad():
                v=model(xv);pv=v.argmax(1).numpy();ce=float(nn.functional.cross_entropy(v,yv_t));score=fast_f1(yv,pv,len(classes))
            if (score,-ce)>key:
                key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_epoch=ep;stale=0
            else:stale+=1
            if stale>=15:break
        info=dict(hidden=h,dropout=d,lr=lr,weight_decay=wd,val_f1=key[0],val_ce=-key[1],best_epoch=best_epoch,epochs=ep,params=sum(p.numel() for p in model.parameters()))
        candidates.append(info)
        if best is None or key>best[0]:
            model.load_state_dict(winner);model.eval()
            with torch.no_grad():
                pv=model(xv).argmax(1).numpy();pe=torch.cat([model(batch).argmax(1) for batch in xe.split(512)]).numpy()
            best=key,info,pv,pe
    key,info,pv,pe=best
    return dict(chosen=info,val_f1=key[0],test_f1=f1(y[te],classes[pe],classes),accuracy=float(np.mean(pe==ye)),
                val_pred=classes[pv].tolist(),test_pred=classes[pe].tolist(),candidates=candidates,
                fit_seconds=time.monotonic()-start)
