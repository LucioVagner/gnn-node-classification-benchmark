"""Audit stored V4 records, regenerate all analytic tables and figures."""
import argparse,gzip,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from benchmark.diagnostic_v4 import REP, BUDGETS, select, splits, synthetic, f1, NULL_REAL, NULL_SYN
from scripts.run_v4 import DATASETS,load_graph
from sklearn.metrics import accuracy_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
def load(p):
    with gzip.open(p,"rt") as f:return json.load(f)
def close(a,b):
    if not np.isclose(a,b,atol=1e-12,rtol=0):raise AssertionError((a,b))
def stats(x):
    return {"mean":float(np.mean(x)),"sd":float(np.std(x,ddof=1)) if len(x)>1 else 0.}
def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--results",type=Path,default=Path("results"));args=p.parse_args()
    out=args.results/"v4_summary";out.mkdir(parents=True,exist_ok=True)
    rows=[];diagnostics=[];graphs=[];warnings=0;nfits=nselected=0
    expected=set(DATASETS)|{f"synthetic-{i:02d}-{j}" for i in range(12) for j in range(4)}
    assert set(p.name.removesuffix(".json.gz") for p in (args.results/"v4").glob("*.json.gz"))==expected
    for f in sorted((args.results/"v4").glob("*.json.gz")):
        r=load(f);g=r["dataset"];s=r["synthetic"];cls=np.asarray(r["classes"])
        if s:x,y,a=synthetic(s["h"],s["signal"],s["degree"],s["seed"])
        else:x,y,a=load_graph(g,args.data,args.extra)
        assert len(r["cases"])==(2 if s else 20)
        assert len(r["null_metadata"])==(4 if s else 8)
        graphs.append({k:v for k,v in r.items() if k not in ("cases","null_metadata","synthetic","classes")}|dict(synthetic=bool(s),h_target=s["h"] if s else None,signal=s["signal"] if s else None,degree_target=s["degree"] if s else None,nclasses=len(cls),max_null_overlap=max(m["edge_overlap"] for m in r["null_metadata"]),mean_null_overlap=np.mean([m["edge_overlap"] for m in r["null_metadata"]])))
        for c in r["cases"]:
            key=(c["train_per_class"],c["val_per_class"])
            tr,va,te=splits(y,c["split"],300 if s else 500)[key]
            assert all(np.array_equal(c[k],idx) for k,idx in zip(("train","val","test"),(tr,va,te)))
            yt,yv=y[te],y[va]
            assert np.array_equal(yt,c["test_truth"]) and np.array_equal(yv,c["val_truth"])
            orig=c["orig"];null=c["null"]
            assert c["selection"]==select(orig,null)
            assert len(null)==len(r["null_metadata"])
            for condition in [orig]+null:
                for k,a in condition.items():
                    nselected+=1;nfits+=len(a["candidates"])
                    warnings+=sum(v["warnings"] for v in a["candidates"])
                    close(a["val_f1"],f1(yv,a["val_pred"],cls));close(a["test_f1"],f1(yt,a["test_pred"],cls))
                    close(a["accuracy"],accuracy_score(yt,a["test_pred"]))
                    winner=max(a["candidates"],key=lambda t:t["val_f1"])
                    close(a["val_f1"],winner["val_f1"]);assert a["C"]==winner["C"]
            sel=c["selection"]; scores={k:orig[v]["test_f1"] for k,v in sel.items()}
            oracle=max(a["test_f1"] for a in orig.values())
            group=dict(graph=g,kind="synthetic" if s else "benchmark",split=c["split"],train=key[0],validation_labels=key[1],h_target=s["h"] if s else np.nan,signal=s["signal"] if s else np.nan,degree_target=s["degree"] if s else np.nan,homophily=r["homophily"])
            rows.append(group|scores|{f"selected_{k}":v for k,v in sel.items()}|dict(constant=c["constant"]["test_f1"],oracle=oracle,gate_minus_validation=scores["gate75"]-scores["validation"],gate_minus_margin=scores["gate75"]-scores["margin"],regret_gate=oracle-scores["gate75"],regret_validation=oracle-scores["validation"]))
            for k in REP[1:]:
                diagnostics.append(group|dict(rep=k,net=orig[k]["test_f1"]-orig["Raw"]["test_f1"],edge=orig[k]["test_f1"]-np.mean([v[k]["test_f1"] for v in null]),val_net=orig[k]["val_f1"]-orig["Raw"]["val_f1"],val_edge=orig[k]["val_f1"]-np.mean([v[k]["val_f1"] for v in null])))
        print("VERIFIED",g,len(r["cases"]),flush=True)
    d=pd.DataFrame(rows);diagn=pd.DataFrame(diagnostics);graph=pd.DataFrame(graphs)
    d.to_csv(out/"selection_cases.csv",index=False);diagn.to_csv(out/"diagnostic_cases.csv",index=False);graph.to_csv(out/"graphs.csv",index=False)
    score_cols=["raw","hop1","hop2","concat","validation","gate75","margin","constant","oracle","gate_minus_validation","gate_minus_margin","regret_gate","regret_validation"]
    def agg(g):
        dd={k:float(g[k].mean()) for k in score_cols}
        z=g.gate_minus_validation.to_numpy()
        dd.update(n=len(g),gain=int(np.sum(z>1e-12)),tie=int(np.sum(abs(z)<=1e-12)),loss=int(np.sum(z< -1e-12)),gate_changed=int((g.selected_gate75!=g.selected_validation).sum()),gate_vs_val_sd=float(g.gate_minus_validation.std()))
        return pd.Series(dd)
    groups=d.groupby(["kind","train"],sort=True).apply(agg,include_groups=False).reset_index()
    groups.to_csv(out/"selection_summary.csv",index=False)
    per=d[d.kind=="benchmark"].groupby(["graph","train"],sort=True).apply(agg,include_groups=False).reset_index();per.to_csv(out/"benchmark_summary.csv",index=False)
    syn=diagn[(diagn.kind=="synthetic")&(diagn.rep=="Hop2")].groupby(["h_target","signal","degree_target","train"])[["net","edge"]].agg(["mean","std"]);syn.to_csv(out/"synthetic_contrasts.csv")
    bench=diagn[(diagn.kind=="benchmark")&(diagn.rep=="Hop2")].groupby(["graph","train"])[["net","edge"]].mean().reset_index();bench.to_csv(out/"benchmark_contrasts.csv",index=False)
    c=load(args.results/"v4_cignn_audit.json.gz");nr=[]
    for v in c["new"]:
        yt=np.asarray(v["test_truth"]);yv=np.asarray(v["val_truth"]);cl=np.arange(5)
        close(v["test_f1"],f1(yt,v["test_pred"],cl));close(v["chosen"]["val_f1"],f1(yv,v["val_pred"],cl));close(v["accuracy"],accuracy_score(yt,v["test_pred"]))
        winner=max(v["candidates"],key=lambda j:(j["val_f1"],-j["val_ce"]));assert winner==v["chosen"]
        nr.append(dict(condition=v["condition"],split=v["split"],seed=v["seed"],test_f1=v["test_f1"],accuracy=v["accuracy"],max_pred_share=max(v["prediction_counts"])/len(yt),predicted_classes=sum(x>0 for x in v["prediction_counts"]),best_epoch=v["chosen"]["best_epoch"],params=v["chosen"]["params"]))
    nc=pd.DataFrame(nr);nc.to_csv(out/"cignn_cases.csv",index=False)
    nc.groupby("condition").agg(n=("test_f1","size"),macro_f1=("test_f1","mean"),sd=("test_f1","std"),accuracy=("accuracy","mean"),max_pred_share=("max_pred_share","mean"),predicted_classes=("predicted_classes","mean"),best_epoch=("best_epoch","mean")).to_csv(out/"cignn_summary.csv")
    nnew=sum(len(v["candidates"]) for v in c["new"])
    metadata=dict(graphs=len(graphs),benchmark_graphs=len(DATASETS),synthetic_graphs=48,selection_cases=len(d),benchmark_cases=int((d.kind=="benchmark").sum()),synthetic_cases=int((d.kind=="synthetic").sum()),classifier_selected_records=nselected,classifier_candidate_fits=nfits,convergence_warnings=warnings,neural_selected_records=len(nr),neural_candidate_fits=nnew)
    (out/"counts.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print(json.dumps(metadata,indent=2));print(groups.to_string(index=False));print(per[["graph","train","validation","gate75","margin","gain","tie","loss","gate_changed"]].to_string(index=False));print(pd.read_csv(out/"cignn_summary.csv").to_string(index=False))
    # Plot selected policy difference per benchmark; descriptive paired SD, not CI.
    fig,ax=plt.subplots(figsize=(7.1,4.2))
    labels=sorted(d[d.kind=="benchmark"].graph.unique());x=np.arange(len(labels))
    for i,(t,col) in enumerate([(5,"#356A8C"),(20,"#B65C36")]):
        part=d[(d.kind=="benchmark")&(d.train==t)].groupby("graph").gate_minus_validation.agg(["mean","std"]).reindex(labels)
        ax.bar(x+(i-.5)*.33,100*part["mean"],.33,yerr=100*part["std"],capsize=2,label=f"{t} train labels/class",color=col)
    ax.axhline(0,color="black",lw=.8);ax.set_xticks(x,labels,rotation=33,ha="right");ax.set_ylabel("Gate75 minus validation only (pp)");ax.legend(frameon=False);fig.tight_layout();fig.savefig(out/"gate_benchmark.pdf");fig.savefig(out/"gate_benchmark.png",dpi=160);plt.close(fig)
    # Synthetic factorial: signs of contrasts by h, signal, density, budget.
    z=diagn[(diagn.kind=="synthetic")&(diagn.rep=="Hop2")&(diagn.train==20)]
    fig,ax=plt.subplots(2,2,figsize=(7,5.2),sharex=True,sharey=True)
    for i,s in enumerate((.3,2.)):
      for j,k in enumerate((6,18)):
        q=z[(z.signal==s)&(z.degree_target==k)].groupby("h_target")[["net","edge"]].mean()*100
        ax[i,j].plot(q.index,q.net,"o-",label="Hop2 − Raw",color="#356A8C")
        ax[i,j].plot(q.index,q.edge,"s-",label="Hop2 − null mean",color="#B65C36")
        ax[i,j].axhline(0,c="gray",lw=.8);ax[i,j].set_title(f"Feature signal {s}, E[degree] {k}",fontsize=9);ax[i,j].set_xticks([.1,1/3,.8],[".1","1/3",".8"])
    ax[0,0].legend(fontsize=8,frameon=False);fig.supxlabel("Target within-class edge share");fig.supylabel("Mean difference (macro-F1 pp)");fig.tight_layout();fig.savefig(out/"synthetic_factorial.pdf");fig.savefig(out/"synthetic_factorial.png",dpi=160);plt.close(fig)
if __name__=="__main__":main()
