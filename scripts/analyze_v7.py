"""Audit each V7 stored candidate/winner and summarize fixed-mask seed sensitivity.
No repeated seed or graph/model row is an independent graph sample.
"""
import argparse,json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from benchmark.diagnostic_v4 import f1,rewired
from benchmark.diagnostic_v5 import uniform_edges
from benchmark.neural_v7 import SEEDS,MLP_PROFILES,AUTHOR_PROFILES
from scripts.run_v5 import read
from scripts.run_v6_official import load
from scripts.run_v7 import PAIRS,conditions,edge_hash

def near(x,y,atol=1e-9):
    assert math.isfinite(float(x)) and abs(float(x)-float(y))<=atol,(x,y)
def winner(candidates,limit):
    return max(range(limit),key=lambda i:(candidates[i]["val_f1"],-candidates[i]["val_ce"]))
def predcheck(values,truth,classes):
    v=np.asarray(values);assert v.shape==truth.shape and np.isin(v,classes).all()
    return v
def audit_record(r,yv,yt,classes,model,seed):
    profiles=MLP_PROFILES if model=="MLP" else AUTHOR_PROFILES
    candidates=r["candidates"];assert len(candidates)==len(profiles) and r["init_seed"]==seed
    for a,p in zip(candidates,profiles):
        assert tuple(a[k] for k in (("hidden","dropout","lr","weight_decay") if model=="MLP" else ("hidden","dropout","lr")))==p
        pv=predcheck(a["val_pred"],yv,classes);near(a["val_f1"],f1(yv,pv,classes))
        assert math.isfinite(a["val_ce"]) and a["val_ce"]>=0
        assert 1<=a["epoch"]<=a["epochs"]<=(100 if model=="MLP" else 80) and a["params"]>0
    for mode,n in [("restricted",4 if model=="MLP" else 2),("expanded",len(profiles))]:
        a=r[mode];i=winner(candidates,n);c=candidates[i];assert a["candidate_index"]==i and a["val_pred"]==c["val_pred"]
        near(a["val_f1"],c["val_f1"]);near(a["val_ce"],c["val_ce"])
        pt=predcheck(a["test_pred"],yt,classes)
        near(a["test_f1"],f1(yt,pt,classes));near(a["accuracy"],np.mean(pt==yt))
    assert (r["expanded"]["val_f1"],-r["expanded"]["val_ce"]) >= (r["restricted"]["val_f1"],-r["restricted"]["val_ce"])

def prefix_audit(z,r,old):
    q=r["restricted"];prior=next(x for x in old["cases"][0]["records"] if x["condition"]==r["condition"] and x["seed"]==r["control_seed"])
    return dict(dataset=z["dataset"],model=z["model"],condition=r["condition"],control_seed=r["control_seed"],
        prior_test_f1=prior["test_f1"],restricted_test_f1=q["test_f1"],delta=q["test_f1"]-prior["test_f1"],
        val_agreement=float(np.mean(np.asarray(q["val_pred"])==prior["val_pred"])),
        test_agreement=float(np.mean(np.asarray(q["test_pred"])==prior["test_pred"])),
        same_profile=int(all(r["candidates"][q["candidate_index"]][k]==prior["chosen"][k] for k in ("hidden","dropout","lr"))))

def summarize(d):
    units=[]
    metrics=["raw","obs","b","e_degree","e_uniform","delta_raw","delta_obs","delta_b","delta_e_degree","delta_e_uniform","b_vs_mlp"]
    for (model,graph,grid),q in d.groupby(["model","dataset","grid"]):
        if len(q)!=5:continue
        assert set(q.seed)==set(SEEDS)
        row=dict(model=model,dataset=graph,grid=grid,n=len(q))
        for k in metrics:
            vals=q[k].dropna().to_numpy()
            if len(vals)!=5:continue
            m=float(vals.mean());sd=float(vals.std(ddof=1));w=float(t.ppf(.975,4)*sd/np.sqrt(5))
            row.update({k:m,k+"_sd":sd,k+"_min":vals.min(),k+"_max":vals.max(),k+"_lo":m-w,k+"_hi":m+w})
        for kind in ("degree","uniform"):
            for th,label in [(0,"rev"),(.01,"rev1"),(.05,"rev5")]:
                col=f"{label}_{kind}";row[col+"_count"]=int(q[col].sum())
                row[col+"_mean"]=int(row["b"] < -th and row["e_"+kind] > th)
                row[col+"_all"]=int(q[col].sum()==5)
        row["grid_rev_agreement_degree"]=q.grid_rev_agreement_degree.mean()
        row["grid_rev_agreement_uniform"]=q.grid_rev_agreement_uniform.mean()
        units.append(row)
    return pd.DataFrame(units)

def analyze(data,extra,new,root,allow_partial=False):
    out=root/"v7_summary";out.mkdir(exist_ok=True,parents=True);paths=sorted((root/"v7_neural").glob("*.json.gz"))
    expected={(g,m,s) for g,m in PAIRS for s in SEEDS};actual=set();graphcache={};prefix=[];seed_rows=[];cond_rows=[];fits=0
    for path in paths:
        z=read(path);g=z["dataset"];m=z["model"];s=z["seed"];key=(g,m,s);assert key in expected and key not in actual;actual.add(key)
        if g not in graphcache:
            x,y,b,mask=load(g,data,extra,new);tr,va,te=mask[0];hashes={("raw",None):hashlib.sha256(b"").hexdigest(),("original",None):edge_hash(b),("concat",None):edge_hash(b)}
            for label,start,func in [("degree",9301,rewired),("uniform",9401,uniform_edges)]:
                for j in range(2):
                    ctrl,meta=func(b,start+j);hashes[(label,start+j)]=edge_hash(ctrl)
            graphcache[g]=(y,b,tr,va,te,hashes,np.unique(y[y>=0]),x.shape[1])
        y,b,tr,va,te,hashes,classes,features=graphcache[g]
        assert z["classes"]==classes.tolist() and z["split"]==0 and z["edges"]==b.nnz//2 and z["nodes"]==len(y) and z["features"]==features
        assert all(np.array_equal(z[k],v) for k,v in [("train",tr),("val",va),("test",te),("val_truth",y[va]),("test_truth",y[te])])
        records=z["records"];assert [(r["condition"],r["control_seed"]) for r in records]==conditions(m)
        old=read(root/("v6_official" if m=="MLP" else "v6_author")/f"{g}-{m}.json.gz") if s==42 else None
        tables={grid:{} for grid in ("restricted","expanded")}
        for r in records:
            cond=(r["condition"],r["control_seed"]);assert r["edge_sha256"]==hashes[cond]
            audit_record(r,y[va],y[te],classes,m,s);fits+=len(r["candidates"])
            if old:prefix.append(prefix_audit(z,r,old))
            for grid in tables:
                q=r[grid];tables[grid][cond]=q["test_f1"]
                cond_rows.append(dict(dataset=g,model=m,seed=s,grid=grid,condition=cond[0],control_seed=cond[1],
                  test_f1=q["test_f1"],accuracy=q["accuracy"],val_f1=q["val_f1"],candidate_index=q["candidate_index"],
                  expanded_new_profile=int(r["expanded"]["candidate_index"]>=(4 if m=="MLP" else 2)),test_gain=r["expanded"]["test_f1"]-r["restricted"]["test_f1"]))
        rows={}
        for grid,score in tables.items():
            row=dict(dataset=g,model=m,seed=s,grid=grid,raw=score["raw",None],obs=score["original",None],concat=score.get(("concat",None)))
            row["b"]=row["obs"]-row["raw"]
            for kind,k0 in [("degree",9301),("uniform",9401)]:
                a=np.array([score[kind,k0+i] for i in range(2)])
                e=row["obs"]-a.mean();l=row["raw"]-a.mean()
                near(e,row["b"]+l)
                row["e_"+kind]=e;row["l_"+kind]=l;row["null_sd_"+kind]=a.std(ddof=1)
                for th,label in [(0,"rev"),(.01,"rev1"),(.05,"rev5")]:row[f"{label}_{kind}"]=int(row["b"] < -th and e > th)
            rows[grid]=row
        for grid,row in rows.items():
            for f in ["raw","obs","b","e_degree","e_uniform"]:row["delta_"+f]=rows["expanded"][f]-rows["restricted"][f]
            for kind in ("degree","uniform"):row["grid_rev_agreement_"+kind]=int(rows["expanded"]["rev_"+kind]==rows["restricted"]["rev_"+kind])
            seed_rows.append(row)
        print("verified",g,m,s,flush=True)
    missing=sorted(expected-actual)
    if not allow_partial:assert not missing,missing
    if not seed_rows:raise ValueError("no complete case-seed")
    d=pd.DataFrame(seed_rows);c=pd.DataFrame(cond_rows);p=pd.DataFrame(prefix)
    feature=d[d.model=="MLP"][["dataset","seed","grid","raw"]].rename(columns={"raw":"matched_mlp_raw"})
    d=d.merge(feature,on=["dataset","seed","grid"],how="left");d["b_vs_mlp"]=d.obs-d.matched_mlp_raw
    u=summarize(d)
    d.to_csv(out/"cases.csv",index=False);c.to_csv(out/"conditions.csv",index=False);p.to_csv(out/"v6_prefix_replay.csv",index=False);u.to_csv(out/"units.csv",index=False)
    if len(u):
        summary=[];bs=[];rng=np.random.default_rng(7707)
        for (grid,model),q in u.groupby(["grid","model"]):
            r=dict(grid=grid,model=model,n_units=len(q),n_case_seeds=len(q)*5)
            for k in ["raw","obs","b","e_degree","e_uniform","b_sd","e_degree_sd","e_uniform_sd","delta_raw","delta_obs","delta_b","delta_e_degree","delta_e_uniform","b_vs_mlp","grid_rev_agreement_degree","grid_rev_agreement_uniform"]:r[k]=q[k].mean() if k in q else None
            for kind in ("degree","uniform"):
                for label in ("rev","rev1","rev5"):
                    for level in ("count","mean","all"):r[f"{label}_{kind}_{level}"]=int(q[f"{label}_{kind}_{level}"].sum())
            summary.append(r)
        a=pd.DataFrame(summary);a.to_csv(out/"by_model.csv",index=False)
        for grid,q in u.groupby("grid"):
            # Equal graph weighting; keep all model units for any resampled identity.
            g=q.groupby("dataset")[["b","e_degree","e_uniform","delta_b","delta_e_degree","delta_e_uniform"]].mean()
            draws=rng.integers(0,len(g),size=(20000,len(g)))
            for k in g.columns:
                vals=g[k].to_numpy();res=vals[draws].mean(1)
                bs.append(dict(grid=grid,metric=k,n_graphs=len(g),mean=vals.mean(),lo=np.quantile(res,.025),hi=np.quantile(res,.975)))
        pd.DataFrame(bs).to_csv(out/"graph_bootstrap.csv",index=False)
        print(a.to_string(index=False))
    r=dict(planned_case_seeds=len(expected),actual_case_seeds=len(actual),planned_fits=2490,candidate_fits=fits,missing=[list(x) for x in missing],
      complete_units=int(len(u)/2),conditions=len(c)//2,prefix_conditions=len(p),
      prefix_exact_test_predictions=int((p.test_agreement==1).sum()) if len(p) else 0,
      prefix_exact_val_predictions=int((p.val_agreement==1).sum()) if len(p) else 0,
      prefix_max_abs_score_delta=float(p.delta.abs().max()) if len(p) else None)
    (out/"counts.json").write_text(json.dumps(r,indent=2)+"\n");print(json.dumps(r,indent=2))
def main():
    a=argparse.ArgumentParser();a.add_argument("--data",type=Path,required=True);a.add_argument("--extra",type=Path,default=Path("data-extra"));a.add_argument("--new",type=Path,default=Path("data-extra-v6"));a.add_argument("--results",type=Path,default=Path("results"));a.add_argument("--partial",action="store_true")
    n=a.parse_args();analyze(n.data,n.extra,n.new,n.results,n.partial)
if __name__=="__main__":main()
