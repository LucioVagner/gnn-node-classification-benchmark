"""Pack exact raw V5 records as bounded, lossless archive parts."""
from pathlib import Path
import argparse,hashlib,json,zipfile
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--block",choices=("core","neural"),required=True);a=p.parse_args()
    dirs=["results/v5"] if a.block=="core" else ["results/v5_neural","results/v5_upstream"]
    members=sorted(f for d in dirs for f in Path(d).glob("*.json.gz"))
    expected=298 if a.block=="core" else 43
    assert len(members)==expected,(len(members),expected)
    archive=Path("archive");archive.mkdir(exist_ok=True);prefix=f"v5-{a.block}"
    dest=archive/(prefix+".zip")
    entries=[]
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_STORED) as z:
        for f in members:
            b=f.read_bytes();name=f.as_posix();info=zipfile.ZipInfo(name,date_time=(2026,12,27,0,0,0));z.writestr(info,b)
            entries.append(dict(path=name,bytes=len(b),sha256=sha(b)))
    data=dest.read_bytes();parts=[]
    for j in range(0,len(data),192*1024):
        b=data[j:j+192*1024];name=f"{prefix}.zip.part{j//(192*1024):03d}"
        (archive/name).write_bytes(b);parts.append(dict(name=name,bytes=len(b),sha256=sha(b)))
    (archive/(prefix+".manifest.json")).write_text(json.dumps(dict(archive_sha256=sha(data),parts=parts,members=entries),indent=2)+"\n")
    print(prefix,len(entries),len(parts),len(data),sha(data))
if __name__=="__main__":main()
