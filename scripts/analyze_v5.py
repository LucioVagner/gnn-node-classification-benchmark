"""Audit recorded predictions and evaluate frozen, graph-disjoint transfer calibrators."""
from __future__ import annotations
import argparse,json,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from benchmark.diagnostic_v4 import splits,synthetic,f1
from benchmark.diagnostic_v5 import feature_measures,label_measure,decompose
from scripts.run_v5 import NAMED,SYN_CELLS,load_named,generated,read

SMOOTH=["ntv","nsv","label_nsv_filled","label_missing","log_label_edges"]
FEATURES={"cal_val":["bval"],"cal_null":["eval"],"cal_dual":["bval","eval"],"cal_smooth":SMOOTH,"cal_val_smooth":["bval"]+SMOOTH,"cal_all":["bval","eval"]+SMOOTH}
FIXED=("raw","hop2","val","null","gate75","feature_nsv","label_nsv")
POLICIES=FIXED+tuple(FEATURES)
QUANTILES=(0,.25,.5,.75,1)


def near(x,y):
    if not np.isclose(x,y,atol=1e-12,rtol=0):raise AssertionError((x,y))


def verify_rep(rec,yv,yt,cls):
    near(rec["val_f1"],f1(yv,rec["val_pred"],cls));near(rec["test_f1"],f1(yt,rec["test_pred"],cls))
    near(rec["accuracy"],np.mean(np.asarray(rec["test_pred"])==yt))
    if "C" in rec:
        winner=max(rec["candidates"],key=lambda v:v["val_f1"]);assert winner["C"]==rec["C"]
        near(winner["val_f1"],rec["val_f1"])
    else:
        winner=max(rec["candidates"],key=lambda v:(v["val_f1"],-v["val_ce"]));assert winner==rec["chosen"]
        near(winner["val_f1"],rec["val_f1"])


def row(name,kind,c,ntv,nsv,label_nsv,observed_edges,orig,null,uniform=None,meta=None):
    raw=orig["Raw"];hop=orig["Hop2"]
    nv=[i["val_f1"] for i in null];nt=[i["test_f1"] for i in null]
    b,e,l=decompose(raw["test_f1"],hop["test_f1"],nt)
    bv,ev,lv=decompose(raw["val_f1"],hop["val_f1"],nv)
    near(e,b+l);near(ev,bv+lv)
    d=dict(graph=name,kind=kind,split=c["split"],train=c["train_per_class"],
           validation=c["val_per_class"],cell=None if meta is None else meta.get("cell"),
           h=None if meta is None else meta["h"],signal=None if meta is None else meta["signal"],
           degree=None if meta is None else meta["degree"],
           raw=raw["test_f1"],hop2=hop["test_f1"],concat=orig["Concat"]["test_f1"],b=b,e=e,l=l,
           bval=bv,eval=ev,lval=lv,ntv=ntv,nsv=nsv,label_nsv=label_nsv,
           label_nsv_filled=.5 if label_nsv is None else label_nsv,label_missing=int(label_nsv is None),log_label_edges=np.log1p(observed_edges),
           observed_edges=observed_edges,**{"gate"+str(int(q*100)):int(bv>0 and hop["val_f1"]>np.quantile(nv,q)) for q in QUANTILES})
    if uniform:
        ue,ul=decompose(raw["test_f1"],hop["test_f1"],[v["test_f1"] for v in uniform])[1:]
        d.update(e_uniform=ue,l_uniform=ul,raw_fit_seconds=raw["fit_seconds"],hop2_fit_seconds=hop["fit_seconds"],
                 degree_null_fit_seconds=sum(v["fit_seconds"] for v in null),uniform_null_fit_seconds=sum(v["fit_seconds"] for v in uniform))
    return d


def development(data,extra,new,results,out):
    rows=[]
    for path in sorted((results/"v4").glob("*.json.gz")):
        graph=read(path);name=graph["dataset"];meta=graph["synthetic"]
        if meta:x,y,a=synthetic(meta["h"],meta["signal"],meta["degree"],meta["seed"])
        else:x,y,a=load_named(name,data,extra,new)
        ntv,nsv=feature_measures(a,x)
        for c in graph["cases"]:
            ids=np.r_[c["train"],c["val"]]
            l,ne=label_measure(a,ids,y[ids])
            rows.append(row(name,"plain" if meta else "named",c,ntv,nsv,l,ne,c["orig"],[i["Hop2"] for i in c["null"]],meta=meta))
        print("DEV",name,flush=True)
    d=pd.DataFrame(rows);assert len(d)==256
    d.to_csv(out/"development.csv",index=False)
    return d


def fresh(data,extra,new,results,out):
    paths=sorted((results/"v5").glob("*.json.gz"))
    expected=set(NAMED)|{f"synthetic-{i:02d}-{j:02d}" for i in range(12) for j in range(24)}
    assert {p.name.removesuffix(".json.gz") for p in paths}==expected
    rows=[];graphrows=[];nselected=nfits=warnings=0
    for path in paths:
        r=read(path);name=r["name"];meta=r["synthetic"];kind=meta["generator"] if meta else "named";cls=np.asarray(r["classes"])
        if meta:
            nm,x,y,a,md=generated(meta["cell"],meta["replicate"]);assert nm==name and md==meta
        else:x,y,a=load_named(name,data,extra,new)
        assert len(r["cases"])==(2 if meta else 12)
        assert [i["seed"] for i in r["controls"] if i["kind"]=="degree_null"]==list(range(8301,8305 if meta else 8309))
        graphrows.append(dict(graph=name,kind=kind,nodes=r["nodes"],edges=r["edges"],features=r["features"],classes=len(cls),
                              homophily=r["homophily"],ntv=r["feature_ntv"],nsv=r["feature_nsv"],rss_kib=r["peak_rss_kib"],
                              degree_sd=r["degree_sd"],seconds=r["wall_seconds"],
                              null_construct_seconds=sum(i["construction_seconds"] for i in r["controls"] if i["kind"]=="degree_null"),
                              null_overlap=np.mean([i["edge_overlap"] for i in r["controls"] if i["kind"]=="degree_null"]),
                              uniform_overlap=np.mean([i["edge_overlap"] for i in r["controls"] if i["kind"]=="uniform_null"])))
        for c in r["cases"]:
            tr,va,te=splits(y,c["split"],300 if meta else 500)[(c["train_per_class"],c["val_per_class"])]
            assert all(np.array_equal(c[k],m) for k,m in zip(("train","val","test"),(tr,va,te)))
            assert np.array_equal(c["val_truth"],y[va]) and np.array_equal(c["test_truth"],y[te])
            l,ne=label_measure(a,np.r_[tr,va],y[np.r_[tr,va]])
            assert l==c["label_nsv"] and ne==c["observed_edges"]
            assert set(c["orig"])=={"Raw","Hop1","Hop2","Concat"}
            assert len(c["degree_null"])==(4 if meta else 8) and len(c["uniform_null"])==2
            for rec in list(c["orig"].values())+c["degree_null"]+c["uniform_null"]:
                verify_rep(rec,y[va],y[te],cls)
                nselected+=1;nfits+=len(rec["candidates"]);warnings+=sum(i["warnings"] for i in rec["candidates"])
            rows.append(row(name,kind,c,r["feature_ntv"],r["feature_nsv"],c["label_nsv"],c["observed_edges"],c["orig"],c["degree_null"],c["uniform_null"],meta))
        print("CHECK",name,flush=True)
    d=pd.DataFrame(rows);assert len(d)==696
    pd.DataFrame(graphrows).to_csv(out/"graphs.csv",index=False)
    return d,dict(core_graphs=len(paths),core_cases=len(d),core_selected=nselected,core_fits=nfits,convergence_warnings=warnings)


def calibrate(dev,d):
    res=d.copy()
    grouping=np.where(d.kind.eq("named"),d.graph,"synthetic-transfer")
    for group,case_idx in d.groupby(grouping).groups.items():
        i=np.asarray(case_idx)
        kind=d.loc[i[0],"kind"]
        pool=dev[(dev.kind=="named") & (dev.graph!=group)] if kind=="named" else dev[dev.kind=="plain"]
        assert len(pool)>0
        for name,cols in FEATURES.items():
            x=pool[cols].to_numpy();z=d.loc[i,cols].to_numpy()
            sc=StandardScaler().fit(x);m=LogisticRegression(C=1,max_iter=1000).fit(sc.transform(x),(pool.b>0).astype(int))
            prob=m.predict_proba(sc.transform(z))[:,1]
            res.loc[i,name]=prob
    for k,p in dict(raw=np.zeros(len(d)),hop2=np.ones(len(d)),val=d.bval,null=d["eval"],gate75=d.gate75,feature_nsv=.5-d.nsv,label_nsv=(.5-d.label_nsv).fillna(0)).items():
        # Fixed rules: choose graph strictly positive (gate/Hop scores 0 or 1).
        res[k+"_score"]=p if k not in ("raw","hop2") else (1. if k=="hop2" else 0.)
        res[k+"_choice"]=(np.asarray(p)>0).astype(int)
    for k in FEATURES:
        res[k+"_score"]=res[k];res[k+"_choice"]=(res[k]>.5).astype(int)
    for k in POLICIES:
        res[k+"_f1"]=np.where(res[k+"_choice"]==1,res.hop2,res.raw)
        res[k+"_regret"]=np.maximum(res.raw,res.hop2)-res[k+"_f1"]
    return res


def summarize(d,out):
    rows=[]; policies=[]; quant=[]
    def diag(g):
        return dict(n=len(g),graphs=g.graph.nunique() if "graph" in g else 1,b=g.b.mean(),e=g.e.mean(),l=g.l.mean(),
                    e_uniform=g.e_uniform.mean(),positive_e=int((g.e>0).sum()),
                    reversal=int(((g.e>0)&(g.b<0)).sum()), false_positive=int(((g.e>0)&(g.b<=0)).sum()),uniform_reversal=int(((g.e_uniform>0)&(g.b<0)).sum()),
                    disagree_null_sign=int(((g.e>0)!=(g.e_uniform>0)).sum()),label_missing=int(g.label_missing.sum()),
                    positive_b=int((g.b>0).sum()))
    groups={"named":d[d.kind=="named"],"new_named":d[(d.kind=="named")&d.graph.isin(("Amazon-Computers","Coauthor-CS"))],
            "familiar_named":d[(d.kind=="named")&~d.graph.isin(("Amazon-Computers","Coauthor-CS"))],
            "plain":d[d.kind=="plain"],"heterogeneous":d[d.kind=="heterogeneous"]}
    for kind,g in groups.items():
        rows.append(dict(group=kind,**diag(g)))
        for k in POLICIES:
            y=(g.b>0).astype(int);pred=g[k+"_choice"];scores=g[k+"_score"]
            policies.append(dict(group=kind,policy=k,n=len(g),choice_hop2=int(pred.sum()),
              balanced_accuracy=balanced_accuracy_score(y,pred) if y.nunique()==2 else None,auc=roc_auc_score(y,scores) if y.nunique()==2 else None,
              macro_f1=g[k+"_f1"].mean(),delta_vs_val=(g[k+"_f1"]-g.val_f1).mean(),regret=g[k+"_regret"].mean()))
        for q in QUANTILES:
            choice=g["gate"+str(int(q*100))]
            f=np.where(choice==1,g.hop2,g.raw)
            quant.append(dict(group=kind,q=q,delta_vs_val=float(np.mean(f-g.val_f1)),changed=int(np.sum(choice!=g.val_choice))))
    pd.DataFrame(rows).to_csv(out/"contrast_summary.csv",index=False)
    pd.DataFrame(policies).to_csv(out/"policy_summary.csv",index=False)
    pd.DataFrame(quant).to_csv(out/"gate_sensitivity.csv",index=False)
    d[d.kind=="named"].groupby(["graph","train"]).apply(lambda g:pd.Series(diag(g)),include_groups=False).to_csv(out/"named_contrasts.csv")
    d[d.kind!="named"].groupby(["kind","h","signal","degree","train"])[["b","e","l","e_uniform"]].agg(["mean","std"]).to_csv(out/"factorial.csv")
    # Preserve dependence: average over the paired budgets and masks within each graph.
    rng=np.random.default_rng(4521);boot=[]
    deltas=["gate75","cal_dual","cal_null","cal_smooth","cal_val","cal_val_smooth","cal_all"]
    for kind in ("named","plain","heterogeneous"):
        g=groups[kind].copy()
        g["reversal_rate"]=((g.e>0)&(g.b<0)).astype(float)
        g["null_increment"]=g.cal_dual_f1-g.cal_val_f1
        g["null_increment_smooth"]=g.cal_all_f1-g.cal_val_smooth_f1
        for k in deltas:g[k+"_delta"]=g[k+"_f1"]-g.val_f1
        cols=["b","e","l","reversal_rate","null_increment","null_increment_smooth"]+[k+"_delta" for k in deltas]
        groupkeys=["graph"] if kind=="named" else ["cell","graph"]
        z=g.groupby(groupkeys)[cols].mean()
        if kind=="named":arr=z.to_numpy();draw=arr[rng.integers(0,len(arr),(2000,len(arr)))].mean(1)
        else:
            blocks=[]
            for _,v in z.groupby(level=0):
                arr=v.to_numpy();blocks.append(arr[rng.integers(0,len(arr),(2000,len(arr)))].mean(1))
            draw=np.mean(blocks,axis=0)
        for j,k in enumerate(cols):boot.append(dict(group=kind,metric=k,mean=float(g[k].mean()),lo=float(np.quantile(draw[:,j],.025)),hi=float(np.quantile(draw[:,j],.975))))
    pd.DataFrame(boot).to_csv(out/"cluster_bootstrap.csv",index=False)
    d.to_csv(out/"cases.csv",index=False)


def neural(results,out):
    paths=sorted((results/"v5_neural").glob("*.json.gz"));rows=[];full=[];nfits=nselected=0
    for path in paths:
        r=read(path);cls=np.asarray(r["classes"]);meta=r["synthetic"]
        kind="named" if not meta else meta["generator"]
        for c in r["cases"]:
            yv=np.asarray(c["val_truth"]);yt=np.asarray(c["test_truth"])
            for a in list(c["orig"].values())+c["degree_null"]+list(c.get("lr",{}).values()):
                verify_rep(a,yv,yt,cls);nfits+=len(a["candidates"]);nselected+=1
            if c["protocol"]=="scarce":
                b,e,l=decompose(c["orig"]["Raw"]["test_f1"],c["orig"]["Hop2"]["test_f1"],[a["test_f1"] for a in c["degree_null"]])
                rows.append(dict(graph=r["name"],kind=kind,split=c["split"],train=c["train_per_class"],raw=c["orig"]["Raw"]["test_f1"],hop2=c["orig"]["Hop2"]["test_f1"],concat=c["orig"]["Concat"]["test_f1"],b=b,e=e,l=l))
            else:
                for model,z in (("MLP",c["orig"]),("LR",c["lr"])):
                    full.append(dict(graph=r["name"],model=model,split=c["split"],train=len(c["train"]),validation=len(c["val"]),test=len(c["test"]),**{k:a["test_f1"] for k,a in z.items()}))
    df=pd.DataFrame(rows);df.to_csv(out/"mlp_cases.csv",index=False)
    pd.DataFrame(full).to_csv(out/"official_splits.csv",index=False)
    if len(df):
        df["reversal"]=(df.e>0)&(df.b<0)
        df.groupby(["kind","train"]).agg(n=("b","size"),b=("b","mean"),e=("e","mean"),l=("l","mean"),raw=("raw","mean"),hop2=("hop2","mean"),concat=("concat","mean"),reversal=("reversal","sum")).to_csv(out/"mlp_summary.csv")
    us=[];upfits=0;upselected=0
    for path in sorted((results/"v5_upstream").glob("*.json.gz")):
        r=read(path)
        for a in r["records"]:
            cls=np.unique(a["val_truth"]);verify_rep(a,np.asarray(a["val_truth"]),np.asarray(a["test_truth"]),cls)
            us.append({k:v for k,v in a.items() if k in ("dataset","model","condition","split","test_f1","accuracy","fit_seconds")}|dict(params=a["chosen"]["params"]))
            upfits+=len(a["candidates"]);upselected+=1
    pd.DataFrame(us).to_csv(out/"upstream_cases.csv",index=False)
    if us:pd.DataFrame(us).groupby(["dataset","model","condition"]).agg(n=("test_f1","size"),mean=("test_f1","mean"),sd=("test_f1","std"),accuracy=("accuracy","mean"),time=("fit_seconds","mean")).to_csv(out/"upstream_summary.csv")
    return dict(mlp_graphs=len(paths),mlp_scarce_cases=len(rows),official_case_models=len(full),
                mlp_and_official_selected=nselected,mlp_and_official_fits=nfits,upstream_selected=upselected,upstream_fits=upfits)


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",required=True,type=Path);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v5"));p.add_argument("--results",type=Path,default=Path("results"));p.add_argument("--development-only",action="store_true");p.add_argument("--neural-only",action="store_true")
    a=p.parse_args();out=a.results/"v5_summary";out.mkdir(exist_ok=True,parents=True)
    if a.neural_only:
        counts=json.loads((out/"counts.json").read_text()) if (out/"counts.json").exists() else {}
        counts.update(neural(a.results,out));(out/"counts.json").write_text(json.dumps(counts,indent=2)+"\n");print(counts);return
    dev=pd.read_csv(out/"development.csv") if (out/"development.csv").exists() else development(a.data,a.extra,a.new,a.results,out)
    if a.development_only:return
    d,counts=fresh(a.data,a.extra,a.new,a.results,out)
    d=calibrate(dev,d);summarize(d,out)
    counts.update(neural(a.results,out));(out/"counts.json").write_text(json.dumps(counts,indent=2)+"\n");print(counts)
if __name__=="__main__":main()
