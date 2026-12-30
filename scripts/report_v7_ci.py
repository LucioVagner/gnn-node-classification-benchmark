"""Cross-environment repeatability report for prespecified Texas MLP seed 43.
A platform-dependent numeric difference is recorded, not silently overwritten.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.run_v5 import read
from scripts.analyze_v7 import audit_record
def main():
    p=argparse.ArgumentParser();p.add_argument("--fresh",type=Path,default=Path("replay/v7_ci/Texas-MLP-43.json.gz"));p.add_argument("--archive",type=Path,default=Path("results/v7_neural/Texas-MLP-43.json.gz"));a=p.parse_args()
    old,new=read(a.archive),read(a.fresh)
    for k in ("dataset","model","seed","split","classes","nodes","edges","features","train","val","test","val_truth","test_truth"):
        assert old[k]==new[k],k
    cls=np.asarray(new["classes"]);yv=np.asarray(new["val_truth"]);yt=np.asarray(new["test_truth"])
    records=[]
    for x,y in zip(old["records"],new["records"]):
        assert (x["condition"],x["control_seed"],x["edge_sha256"])==(y["condition"],y["control_seed"],y["edge_sha256"])
        audit_record(y,yv,yt,cls,"MLP",43)
        for grid in ("restricted","expanded"):
            p,q=x[grid],y[grid]
            records.append(dict(condition=x["condition"],control_seed=x["control_seed"],grid=grid,
                test_delta=q["test_f1"]-p["test_f1"],test_prediction_agreement=float(np.mean(np.asarray(p["test_pred"])==q["test_pred"])),
                validation_prediction_agreement=float(np.mean(np.asarray(p["val_pred"])==q["val_pred"])),same_profile=p["candidate_index"]==q["candidate_index"]))
    assert len(records)==14
    summary=dict(n=len(records),all_exact_test_predictions=all(r["test_prediction_agreement"]==1 for r in records),
      max_abs_test_delta=max(abs(r["test_delta"]) for r in records),min_prediction_agreement=min(r["test_prediction_agreement"] for r in records),records=records)
    print("V7_CROSS_ENVIRONMENT_REPORT",json.dumps(summary))
if __name__=="__main__":main()
