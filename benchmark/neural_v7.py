"""V7 nested validation-only grid selection; no use of test data for selecting checkpoints."""
import copy
import time
from types import SimpleNamespace as NS
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from benchmark.diagnostic_v4 import f1
from benchmark.mlp_v5 import fast_f1,PROFILES as MLP_OLD
from benchmark.upstream_v6 import PROFILES as AUTHOR_OLD

SEEDS=(42,43,44,45,46)
MLP_PROFILES=MLP_OLD+((32,.25,.003,.0005),(128,.25,.003,.0001))
AUTHOR_PROFILES=AUTHOR_OLD+((32,0.,.001),(64,.25,.002))

def candidate_winner(candidates,limit=None):
    """Earliest candidate wins exact ties; validation only, never test score."""
    n=len(candidates) if limit is None else limit
    return max(range(n),key=lambda i:(candidates[i]["val_f1"],-candidates[i]["val_ce"]))

def choice_record(i,candidates,predictions,ytest,classes):
    pv=candidates[i]["val_pred"];pt=predictions[i]
    return dict(candidate_index=i,val_f1=candidates[i]["val_f1"],val_ce=candidates[i]["val_ce"],
        test_f1=f1(ytest,pt,classes),accuracy=float(np.mean(np.asarray(pt)==ytest)),
        val_pred=pv,test_pred=pt)

def run_grid(build,profiles,old_count,seed,yv,ytest,classes,epochs,patience,train_step,validate,predict_test,mlp=False):
    """One fit per profile. Only prefix/global validation winners get test predictions."""
    candidates=[];states={};models={};start=time.monotonic()
    for i,profile in enumerate(profiles):
        torch.manual_seed(seed);np.random.seed(seed)
        model,opt=build(profile)
        key=(-1.,-float("inf"));stale=0;winner=None;best_epoch=0
        for ep in range(1,epochs+1):
            model.train();train_step(model,opt)
            model.eval()
            with torch.no_grad():
                pv,ce=validate(model);score=fast_f1(yv,pv,len(classes))
            if (score,-ce)>key:
                key=(score,-ce);winner=copy.deepcopy(model.state_dict());best_epoch=ep;best_pv=pv.copy();stale=0
            else:stale+=1
            if stale>=patience:break
        h,d,lr,*rest=profile
        info=dict(hidden=h,dropout=d,lr=lr,val_f1=key[0],val_ce=-key[1],epoch=best_epoch,epochs=ep,
                  params=sum(p.numel() for p in model.parameters()),val_pred=classes[best_pv].tolist())
        if mlp:info["weight_decay"]=rest[0]
        candidates.append(info)
        # Retain current global/prefix winner states only.
        keep={candidate_winner(candidates),candidate_winner(candidates,min(old_count,len(candidates)))}
        if i in keep:states[i]=winner;models[i]=model
        for discarded in set(states)-keep:del states[discarded];del models[discarded]
    a,b=candidate_winner(candidates,old_count),candidate_winner(candidates)
    predictions={}
    for i in {a,b}:
        model=models[i];model.load_state_dict(states[i]);model.eval()
        with torch.no_grad():predictions[i]=classes[predict_test(model)].tolist()
    return dict(init_seed=seed,candidates=candidates,restricted=choice_record(a,candidates,predictions,ytest,classes),
            expanded=choice_record(b,candidates,predictions,ytest,classes),fit_seconds=time.monotonic()-start)

def fit_v7_mlp(parts,y,mask,classes,seed):
    tr,va,te=mask
    z=lambda i:np.column_stack([p[i] for p in parts]) if len(parts)>1 else parts[0][i]
    train=z(tr);sc=StandardScaler().fit(train)
    xt=torch.from_numpy(sc.transform(train).astype(np.float32,copy=False))
    xv=torch.from_numpy(sc.transform(z(va)).astype(np.float32,copy=False))
    xe=torch.from_numpy(sc.transform(z(te)).astype(np.float32,copy=False))
    yt=np.searchsorted(classes,y[tr]);yv=np.searchsorted(classes,y[va]);yt_t=torch.from_numpy(yt);yv_t=torch.from_numpy(yv)
    def build(profile):
        h,d,lr,wd=profile;model=nn.Sequential(nn.Linear(xt.shape[1],h),nn.ReLU(),nn.Dropout(d),nn.Linear(h,len(classes)))
        return model,torch.optim.Adam(model.parameters(),lr=lr,weight_decay=wd)
    def train_step(model,opt):
        for ids in torch.randperm(len(xt)).split(256):
            opt.zero_grad();loss=nn.functional.cross_entropy(model(xt[ids]),yt_t[ids])
            if not torch.isfinite(loss):raise RuntimeError("nonfinite MLP loss")
            loss.backward();opt.step()
    def validate(model):
        v=model(xv);return v.argmax(1).numpy(),float(nn.functional.cross_entropy(v,yv_t))
    return run_grid(build,MLP_PROFILES,len(MLP_OLD),seed,yv,y[te],classes,100,15,train_step,validate,
        lambda model:torch.cat([model(batch).argmax(1) for batch in xe.split(512)]).numpy(),mlp=True)

def fit_v7_author(name,up,x,edge,y,mask,classes,seed,kind=None,cache=None):
    tr,va,te=mask;yi=np.searchsorted(classes,y);yv=yi[va];nclasses=len(classes)
    x=torch.from_numpy(x);yt=torch.as_tensor(yi,dtype=torch.long)
    if name=="c-IGNN":
        from torch_sparse import SparseTensor
        from ignn.models import IGNN
        from ignn.configs import INConf
        e=SparseTensor(row=torch.from_numpy(edge[0]).long(),col=torch.from_numpy(edge[1]).long(),sparse_sizes=(len(x),len(x)))
        cfg=INConf(name=kind,n_hops=3,add_self_loop=True,remove_self_loop=False,symm_norm=True,row_normalized=False,fast=True,save_dir=str(cache.resolve()))
        def build(profile):
            h,d,lr=profile
            model=IGNN(x.shape[1],h,nclasses,n_epochs=80,lr=lr,l2_coef=.0005,early_stop=12,device=torch.device("cpu"),
                pre_dropout=d,hid_dropout=d,clf_dropout=d,n_hops=3,IN="IN-SN",RN="concat",n_layers=1,
                loss="ce",fast=True,pre_lin=False,norm_type="none",act_type="relu",agg_type="gcn")
            return model,model.optimizer
        def forward(model):return model.classifier(model(e,x,cfg,torch.device("cpu")))
    else:
        e=torch.tensor(edge,dtype=torch.long);datum=NS(x=x,edge_index=e,graph={"node_feat":x,"edge_index":e})
        def build(profile):
            h,d,lr=profile
            if name=="GPR-GNN":
                model=up[0].GPRGNN(NS(num_features=x.shape[1],num_classes=nclasses),
                    NS(hidden=h,ppnp="GPR_prop",K=10,alpha=.1,Init="PPR",Gamma=None,dprate=0.,dropout=d))
            elif name=="SGFormer":
                gnn=up[2].GCN(x.shape[1],h,h,num_layers=2,dropout=d,use_bn=True)
                model=up[1].SGFormer(x.shape[1],h,nclasses,num_layers=1,num_heads=1,alpha=.5,dropout=d,use_bn=True,use_residual=True,use_weight=True,use_graph=True,graph_weight=.5,gnn=gnn,aggregate="add")
            else:raise ValueError(name)
            return model,torch.optim.Adam(model.parameters(),lr=lr,weight_decay=.0005)
        def forward(model):return model(datum)
    lossfn=nn.functional.nll_loss if name=="GPR-GNN" else nn.functional.cross_entropy
    def train_step(model,opt):
        opt.zero_grad();z=forward(model);l=lossfn(z[tr],yt[tr])
        if not torch.isfinite(l):raise RuntimeError(f"nonfinite {name}")
        l.backward();opt.step()
    def validate(model):
        v=forward(model)[va];return v.argmax(1).numpy(),float(lossfn(v,yt[va]))
    return run_grid(build,AUTHOR_PROFILES,len(AUTHOR_OLD),seed,yv,y[te],classes,80,12,train_step,validate,
        lambda model:forward(model)[te].argmax(1).numpy())

