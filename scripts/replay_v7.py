"""Verify re-executed fixed V7 fixtures; tolerate only resource/numeric noise."""
import argparse
from pathlib import Path
import numpy as np
from scripts.run_v5 import read
SKIP={"wall_seconds","peak_rss_kib","fit_seconds"}
FIXTURES=("Texas-MLP-43.json.gz","Texas-c-IGNN-43.json.gz")
def compare(a,b,path=""):
    if isinstance(a,dict):
        assert isinstance(b,dict) and set(a)==set(b),path
        for k in a:
            if k not in SKIP:compare(a[k],b[k],f"{path}.{k}")
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b),path
        for i,(x,y) in enumerate(zip(a,b)):compare(x,y,f"{path}[{i}]")
    elif isinstance(a,float):
        assert np.isclose(a,b,rtol=0,atol=1e-7), (path,a,b)
    else:assert a==b,(path,a,b)
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,default=Path("results/v7_neural"));p.add_argument("--replay",type=Path,default=Path("results/v7_replay"));a=p.parse_args()
    for name in FIXTURES:
        compare(read(a.archive/name),read(a.replay/name));print("fixture verified",name)
if __name__=="__main__":main()
