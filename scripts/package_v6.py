"""Lossless, integrity-checked parts of the V6 raw result archive."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--block",choices=("theory","official"),required=True);p.add_argument("--partial",action="store_true");a=p.parse_args()
    roots=["v6_theory"] if a.block=="theory" else ["v6_official","v6_author"]
    members=sorted(f for d in roots for f in (Path("results")/d).glob("*.json.gz"))
    expect=96 if a.block=="theory" else 25
    if not a.partial:assert len(members)==expect,(len(members),expect)
    assert members
    folder=Path("archive");folder.mkdir(exist_ok=True);prefix="v6-"+a.block;dest=folder/(prefix+".zip")
    items=[]
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_STORED) as z:
        for f in members:
            b=f.read_bytes();p=zipfile.ZipInfo(f.as_posix(),date_time=(2026,12,30,0,0,0));z.writestr(p,b);items.append(dict(path=f.as_posix(),bytes=len(b),sha256=sha(b)))
    b=dest.read_bytes();parts=[]
    for p in folder.glob(prefix+".zip.part*"):p.unlink()
    for i in range(0,len(b),192*1024):
        x=b[i:i+192*1024];name=f"{prefix}.zip.part{i//(192*1024):03d}";(folder/name).write_bytes(x);parts.append(dict(name=name,bytes=len(x),sha256=sha(x)))
    (folder/(prefix+".manifest.json")).write_text(json.dumps(dict(archive_sha256=sha(b),expected_members=expect,complete=len(members)==expect,parts=parts,members=items),indent=2)+"\n")
    print(prefix,len(items),len(parts),len(b),sha(b))
if __name__=="__main__":main()
