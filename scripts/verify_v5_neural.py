"""Verify V5 neural records against the core masks and the pinned official partitions."""
import argparse
from pathlib import Path
import numpy as np
from scripts.run_v5 import read,load_named
from scripts.run_v5_mlp import official_masks
from scripts.analyze_v5 import verify_rep

def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--extra",type=Path,default=Path("data-extra"));p.add_argument("--new",type=Path,default=Path("data-extra-v5"));p.add_argument("--results",type=Path,default=Path("results"));a=p.parse_args()
    r=a.results; counts=dict(scarce=0,official=0,author=0)
    def match(c,d):
        assert all(c[k]==d[k] for k in ("train","val","test","val_truth","test_truth"))
    for path in sorted((r/"v5_neural").glob("*.json.gz")):
        z=read(path);name=z["name"];core=read(r/"v5"/path.name);cls=np.asarray(core["classes"])
        assert core["classes"]==z["classes"]
        masks={(c["split"],c["train_per_class"]):c for c in core["cases"]}
        if any(c["protocol"]=="official" for c in z["cases"]):
            _,y,_=load_named(name,a.data,a.extra,a.new)
            official=dict(official_masks(name,y,a.data,a.extra))
        for c in z["cases"]:
            if c["protocol"]=="scarce":
                match(c,masks[c["split"],c["train_per_class"]]);counts["scarce"]+=1
                assert len(c["degree_null"])==2 and set(c["orig"])=={"Raw","Hop2","Concat"}
            else:
                tr,va,te=official[c["split"]]
                assert all(np.array_equal(c[k],m) for k,m in zip(("train","val","test"),(tr,va,te)))
                assert np.array_equal(c["val_truth"],y[va]) and np.array_equal(c["test_truth"],y[te])
                counts["official"]+=1
                assert set(c["orig"])==set(c["lr"])=={"Raw","Hop2","Concat"} and not c["degree_null"]
            for rec in list(c["orig"].values())+c["degree_null"]+list(c.get("lr",{}).values()):
                verify_rep(rec,np.asarray(c["val_truth"]),np.asarray(c["test_truth"]),cls)
    for path in sorted((r/"v5_upstream").glob("*.json.gz")):
        z=read(path);core=read(r/"v5"/(z["dataset"]+".json.gz"));cls=np.asarray(core["classes"])
        masks={c["split"]:c for c in core["cases"] if c["train_per_class"]==20}
        assert {(c["split"],c["condition"]) for c in z["records"]}=={(i,j) for i in (4201,4202) for j in ("original","degree-null","identity")}
        for c in z["records"]:
            match(c,masks[c["split"]]);verify_rep(c,np.asarray(c["val_truth"]),np.asarray(c["test_truth"]),cls)
            counts["author"]+=1
    assert counts==dict(scarce=108,official=18,author=54),counts
    print("Verified masks, truth and selected metrics:",counts)
if __name__=="__main__":main()
