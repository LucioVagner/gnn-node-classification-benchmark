"""Verify metrics and selection from restored records without accessing input datasets.
Full independent source-mask verification is performed by analyze_v7.
"""
import argparse
from pathlib import Path
import numpy as np
from benchmark.neural_v7 import SEEDS
from scripts.run_v5 import read
from scripts.run_v7 import PAIRS,conditions
from scripts.analyze_v7 import audit_record
def main():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,default=Path("."));p.add_argument("--partial",action="store_true");a=p.parse_args()
    actual=set();fits=0
    for f in sorted((a.root/"results/v7_neural").glob("*.json.gz")):
        z=read(f);g,m,s=z["dataset"],z["model"],z["seed"];assert (g,m) in PAIRS and s in SEEDS and (g,m,s) not in actual;actual.add((g,m,s))
        cls=np.asarray(z["classes"]);yv=np.asarray(z["val_truth"]);yt=np.asarray(z["test_truth"])
        assert [(r["condition"],r["control_seed"]) for r in z["records"]]==conditions(m)
        for r in z["records"]:audit_record(r,yv,yt,cls,m,s);fits+=len(r["candidates"])
    if not a.partial:assert actual=={(g,m,s) for g,m in PAIRS for s in SEEDS} and fits==2490
    print("verified serialized candidate validation scores and both selected test predictions",len(actual),fits)
if __name__=="__main__":main()
