"""Retrieve official upstream files and verify against the experiment's SHA-256 manifest."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen, Request
import tempfile
import shutil

def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--data",type=Path,default=Path("data"))
    parser.add_argument("--manifest",type=Path,default=Path("data_manifest.json"))
    args=parser.parse_args()
    manifest=json.loads(args.manifest.read_text())
    for ds,files in manifest.items():
        for item in files:
            path=args.data/item["relative_path"]
            path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():
                if digest(path)!=item["sha256"]:
                    raise ValueError(f"Existing raw data hash mismatches: {path}. Keep a backup and obtain the recorded version.")
            else:
                with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as tmp:
                    temp_path=Path(tmp.name)
                try:
                    with urlopen(Request(item["url"],headers={"User-Agent":"gnn-reproducibility-artifact/1.0"}),timeout=120) as response,temp_path.open("wb") as dest:
                        shutil.copyfileobj(response,dest)
                    if digest(temp_path)!=item["sha256"]:
                        raise ValueError(f"Upstream bytes changed: {item['url']}. Retrieve the original revision matching the manifest.")
                    temp_path.rename(path)
                finally:
                    if temp_path.exists(): temp_path.unlink()
            print("VERIFIED",ds,path.name,flush=True)
if __name__=="__main__":
    main()
