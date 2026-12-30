"""Verify archive SHA-256, every binary part and every member; safely restore."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path,PurePosixPath
def sha(b):return hashlib.sha256(b).hexdigest()
def restore(archive=Path("archive"),dest=Path(".")):
    m=json.loads((archive/"v7-neural.manifest.json").read_text());parts=[]
    for r in m["parts"]:
        assert PurePosixPath(r["name"]).name==r["name"]
        b=(archive/r["name"]).read_bytes();assert len(b)==r["bytes"] and sha(b)==r["sha256"];parts.append(b)
    raw=b"".join(parts);assert sha(raw)==m["archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        assert len(z.namelist())==len(m["members"]) and set(z.namelist())=={r["path"] for r in m["members"]}
        for r in m["members"]:
            p=PurePosixPath(r["path"]);assert not p.is_absolute() and ".." not in p.parts and len(p.parts)==3 and p.parts[0]=="results" and p.parts[1] in ("v7_neural","v7_replay") and str(p).endswith(".json.gz")
            b=z.read(str(p));assert len(b)==r["bytes"] and sha(b)==r["sha256"]
            d=dest/str(p);d.parent.mkdir(parents=True,exist_ok=True)
            if d.exists():assert d.read_bytes()==b,f"refusing to overwrite {d}"
            else:d.write_bytes(b)
    print("restored and verified V7",m["main_count"],m["replay_count"],"complete",m["complete"])
def main():
    p=argparse.ArgumentParser();p.add_argument("--archive",type=Path,default=Path("archive"));p.add_argument("--dest",type=Path,default=Path("."));a=p.parse_args();restore(a.archive,a.dest)
if __name__=="__main__":main()
