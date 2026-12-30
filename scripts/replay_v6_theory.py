"""Re-run two committed mechanism fixtures and compare decoded numeric records."""
import subprocess,tempfile,sys
from pathlib import Path
from scripts.run_v5 import read
import math
def equivalent(a,b):
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(equivalent(a[k],b[k]) for k in a)
    if isinstance(a,list):return len(a)==len(b) and all(equivalent(x,y) for x,y in zip(a,b))
    if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-7,abs_tol=1e-8)
    return a==b
def main():
    with tempfile.TemporaryDirectory() as d:
        for cell,j in [(0,0),(4,4)]:
            name=f"mechanism-{cell:02d}-{j:02d}.json.gz"
            subprocess.run([sys.executable,"-m","scripts.run_v6_theory","--shard",str(j),"--cell",str(cell),"--out",d],check=True)
            assert equivalent(read(Path(d)/name),read(Path("results/v6_theory")/name)),name
            print("fixture verified",name)
if __name__=="__main__":main()
