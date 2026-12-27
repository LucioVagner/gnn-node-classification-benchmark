"""Fetch the three additional V4 benchmark files and verify SHA-256."""
import argparse,hashlib,json
from pathlib import Path
from urllib.request import urlopen,Request
import tempfile,shutil
def main():
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,default=Path("data-extra"));args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for k,r in json.loads(Path("data_extra_manifest.json").read_text()).items():
        path=args.output/r["relative_path"]
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=args.output,delete=False) as temp:
                t=Path(temp.name)
                try:
                    with urlopen(Request(r["url"],headers={"User-Agent":"gnn-v4-artifact"}),timeout=180) as s: shutil.copyfileobj(s,temp)
                except Exception:t.unlink(missing_ok=True);raise
            if hashlib.sha256(t.read_bytes()).hexdigest()!=r["sha256"]:t.unlink();raise ValueError("Hash mismatch")
            t.replace(path)
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r["sha256"]:raise ValueError(f"Hash mismatch: {path}")
        print("VERIFIED",k,path.name)
if __name__=="__main__":main()
