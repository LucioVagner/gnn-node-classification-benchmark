"""Audit V6 records and summarize matched comparisons without treating masks as independent graphs."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark.diagnostic_v4 import f1
from benchmark.mechanism_v6 import conditional,regular_binary_example
from scripts.analyze_v5 import verify_rep
from scripts.run_v5 import read
from scripts.run_v6_official import load,GRAPHS,SMALL

def theory(results,out):
    rr=[];con=[]
    paths=sorted((results/"v6_theory").glob("*.json.gz"))
    for path in paths:
        z=read(path);r=pd.DataFrame(z["records"]);assert len(r)==10 and len(r[r.condition=="degree"])==len(r[r.condition=="uniform"])==4
        assert all(len(x)==64 for x in r.mc_by_draw)
        assert np.allclose(r.mc_accuracy,[np.mean(x) for x in r.mc_by_draw],rtol=0,atol=1e-12)
        for rec in z["records"]:
            con.append({k:z[k] for k in ("name","kind","h","delta","degree","cell")}|{k:rec[k] for k in ("condition","seed","expected_accuracy","mc_accuracy","q_mean","effective_n_mean","margin_mean","min_margin_mean")})
        raw=r[r.condition=="raw"].expected_accuracy.item();obs=r[r.condition=="original"].expected_accuracy.item();b=obs-raw
        d=r[r.condition=="degree"].expected_accuracy.mean();u=r[r.condition=="uniform"].expected_accuracy.mean()
        rr.append(dict(name=z["name"],kind=z["kind"],h=z["h"],delta=z["delta"],degree=z["degree"],raw=raw,obs=obs,
                       null_degree=d,null_uniform=u,b=b,e_degree=obs-d,e_uniform=obs-u,rev_degree=int(b<0 and obs>d),rev_uniform=int(b<0 and obs>u),
                       rev1_degree=int(b<-.01 and obs>d+.01),rev5_degree=int(b<-.05 and obs>d+.05),
                       rev1_uniform=int(b<-.01 and obs>u+.01),rev5_uniform=int(b<-.05 and obs>u+.05),
                       mc_abs_mean=float(np.abs(r.mc_accuracy-r.expected_accuracy).mean())))
    df=pd.DataFrame(rr);c=pd.DataFrame(con)
    df.to_csv(out/"theory_graphs.csv",index=False);c.to_csv(out/"theory_conditions.csv",index=False)
    df.groupby(["kind","h","delta","degree"]).agg(n=("b","size"),b=("b","mean"),e_degree=("e_degree","mean"),e_uniform=("e_uniform","mean"),
            rev_degree=("rev_degree","sum"),rev_uniform=("rev_uniform","sum"),rev1_degree=("rev1_degree","sum"),rev5_degree=("rev5_degree","sum")).to_csv(out/"theory_factorial.csv")
    print("THEORY",len(df),len(c),df[["rev_degree","rev_uniform","rev1_degree","rev5_degree","rev1_uniform","rev5_uniform"]].sum().to_dict(),"MC mean/max error",float(abs(c.expected_accuracy-c.mc_accuracy).mean()),float(abs(c.expected_accuracy-c.mc_accuracy).max()))
    return dict(theory_graphs=len(df),theory_conditions=len(c),theory_draws_per_condition=64,mc_abs_error_mean=float(abs(c.expected_accuracy-c.mc_accuracy).mean()),mc_abs_error_max=float(abs(c.expected_accuracy-c.mc_accuracy).max()),
      theory_reversals_degree=int(df.rev_degree.sum()),theory_reversals_uniform=int(df.rev_uniform.sum()))

def audit(results,out,data,extra,new,allow_partial):
    rr=[];conditions=[];coverage=[];counts={"LR":0,"MLP":0,"GPR-GNN":0,"SGFormer":0,"c-IGNN":0};warning_total=0
    paths=sorted((results/"v6_official").glob("*.json.gz"))+sorted((results/"v6_author").glob("*.json.gz"))
    expected={(n,"LR") for n in GRAPHS}|{(n,m) for n in SMALL for m in ("MLP","GPR-GNN","SGFormer")}|{(n,"c-IGNN") for n in ("Texas","Chameleon-filtered")}
    actual=set();cache={}
    for path in paths:
        z=read(path);name=z["dataset"];model=z["model"];assert (name,model) not in actual;actual.add((name,model))
        if name not in cache:
            _,y,g,m=load(name,data,extra,new);cache[name]=(y,m,g.nnz//2)
        y,m,edges=cache[name];cls=np.unique(y[y>=0])
        assert z["classes"]==cls.tolist() and z["edges"]==edges and len(z["cases"])==len(m)
        for r,mask in zip(z["cases"],m):
            tr,va,te=mask
            assert all(np.array_equal(r[k],v) for k,v in zip(("train","val","test"),mask))
            assert np.array_equal(r["val_truth"],y[va]) and np.array_equal(r["test_truth"],y[te])
            if model=="LR":coverage.append(dict(dataset=name,split=r["split"],nodes=len(y),edges=edges,features=z["features"],classes=len(cls),train=len(tr),val=len(va),test=len(te),train_classes=len(np.unique(y[tr])),val_classes=len(np.unique(y[va])),test_classes=len(np.unique(y[te]))))
            records=r["records"]
            scores={}
            for a in records:
                verify_rep(a,y[va],y[te],cls)
                key=(a["condition"],a["seed"])
                assert key not in scores;scores[key]=a["test_f1"];counts[model]+=len(a["candidates"])
                warning_total+=sum(c.get("warnings",0) for c in a["candidates"])
                conditions.append(dict(dataset=name,model=model,split=r["split"],condition=a["condition"],seed=a["seed"],test_f1=a["test_f1"],accuracy=a["accuracy"],val_f1=a["val_f1"],fit_seconds=a["fit_seconds"],candidate_fits=len(a["candidates"])))
            n=12 if model=="LR" else 2
            raw=scores["raw",None];obs=scores["original",None];b=obs-raw
            res=dict(dataset=name,model=model,split=r["split"],raw=raw,obs=obs,concat=scores.get(("concat",None)),b=b)
            for label,s0 in (("degree",9301),("uniform",9401)):
                arr=np.array([scores[label,s] for s in range(s0,s0+n)])
                e=obs-arr.mean()
                res.update({f"e_{label}":e,f"l_{label}":raw-arr.mean(),f"rev_{label}":int(b<0 and e>0),f"rev1_{label}":int(b<-.01 and e>.01),f"rev5_{label}":int(b<-.05 and e>.05),f"null_sd_{label}":arr.std(ddof=1),f"all_below_{label}":int(obs>arr.max()),f"fraction_below_{label}":float((obs>arr).mean()),f"min_{label}":arr.min(),f"max_{label}":arr.max()})
                assert np.isclose(e,b+res[f"l_{label}"],atol=1e-12)
                for k in (2,4,8,12):
                    if n>=k:res[f"e_{label}_{k}"]=obs-arr[:k].mean()
            res["null_sign_diff"]=int((res["e_degree"]>0)!=(res["e_uniform"]>0))
            rr.append(res)
        print("verified",name,model,flush=True)
    if not allow_partial:assert actual==expected,(expected-actual,actual-expected)
    if not rr:return {}
    d=pd.DataFrame(rr);c=pd.DataFrame(conditions);cover=pd.DataFrame(coverage)
    if "MLP" in set(d.model):
        mlp=d[d.model=="MLP"][["dataset","split","raw"]].rename(columns={"raw":"matched_mlp_raw"})
        d=d.merge(mlp,on=["dataset","split"],how="left");d["b_vs_mlp"]=d.obs-d.matched_mlp_raw
    d.to_csv(out/"official_cases.csv",index=False);c.to_csv(out/"official_conditions.csv",index=False);cover.to_csv(out/"coverage.csv",index=False)
    cols=["b","e_degree","e_uniform","raw","obs","concat","null_sd_degree","null_sd_uniform"]
    summaries=d.groupby(["model","dataset"]).agg(n=("b","size"),**{v:(v,"mean") for v in cols},**{v:(v,"sum") for v in ("rev_degree","rev_uniform","rev1_degree","rev5_degree","rev1_uniform","rev5_uniform","null_sign_diff")})
    summaries.to_csv(out/"official_by_graph.csv")
    overall=d.groupby("model").agg(n=("b","size"),**{v:(v,"mean") for v in cols},**{v:(v,"sum") for v in ("rev_degree","rev_uniform","rev1_degree","rev5_degree","rev1_uniform","rev5_uniform","null_sign_diff")})
    overall.to_csv(out/"official_by_model.csv")
    print(overall.to_string());print("fits",counts,"warnings",warning_total,"missing",sorted(expected-actual))
    return dict(official_files=len(actual),official_cases_by_model={k:int(v) for k,v in d.model.value_counts().items()},candidate_fits=counts,total_candidate_fits=sum(counts.values()),convergence_warnings=warning_total,missing=[list(x) for x in sorted(expected-actual)])

def main():
    p=argparse.ArgumentParser();p.add_argument("--results",type=Path,default=Path("results"));p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v6"));p.add_argument("--partial",action="store_true");a=p.parse_args()
    out=a.results/"v6_summary";out.mkdir(exist_ok=True,parents=True)
    r=theory(a.results,out)
    if not a.partial:assert r["theory_graphs"]==96
    r.update(audit(a.results,out,a.data,a.extra,a.new,a.partial))
    (out/"counts.json").write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
