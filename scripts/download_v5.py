"""Fetch only pinned new public inputs; verify byte length and hashes."""
import argparse,hashlib,json,urllib.request
from pathlib import Path
def git_blob(b):return hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--manifest",type=Path,default=Path("data_v5_manifest.json"));p.add_argument("--dest",type=Path,default=Path("data-extra-v5"));p.add_argument("--models",type=Path,default=Path("upstream-v5"));a=p.parse_args()
    for i in json.loads(a.manifest.read_text()):
        dst=(a.models if i["kind"]=="model" else a.dest)/i["filename"];dst.parent.mkdir(parents=True,exist_ok=True)
        if not dst.exists():dst.write_bytes(urllib.request.urlopen(i["url"],timeout=180).read())
        b=dst.read_bytes()
        assert len(b)==i["bytes"] and git_blob(b)==i["git_blob"] and hashlib.sha256(b).hexdigest()==i["sha256"],dst
        print("verified",dst)
if __name__=="__main__":main()
