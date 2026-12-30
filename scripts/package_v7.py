"""Package exact V7 results and the two separate re-execution fixtures."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument("--partial",action="store_true");a=p.parse_args()
    main=sorted(Path("results/v7_neural").glob("*.json.gz"));replay=sorted(Path("results/v7_replay").glob("*.json.gz"));members=main+replay
    if not a.partial:assert len(main)==85 and len(replay)==2,(len(main),len(replay))
    assert main
    archive=Path("archive");archive.mkdir(exist_ok=True);name="v7-neural";dest=archive/(name+".zip");rows=[]
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_STORED) as z:
        for f in members:
            b=f.read_bytes();z.writestr(zipfile.ZipInfo(f.as_posix(),date_time=(2026,12,30,0,0,0)),b)
            rows.append(dict(path=f.as_posix(),bytes=len(b),sha256=sha(b)))
    b=dest.read_bytes();parts=[]
    for f in archive.glob(name+".zip.part*"):f.unlink()
    for i in range(0,len(b),192*1024):
        chunk=b[i:i+192*1024];fname=f"{name}.zip.part{i//(192*1024):03d}";(archive/fname).write_bytes(chunk)
        parts.append(dict(name=fname,bytes=len(chunk),sha256=sha(chunk)))
    (archive/(name+".manifest.json")).write_text(json.dumps(dict(archive_sha256=sha(b),main_count=len(main),replay_count=len(replay),complete=len(main)==85 and len(replay)==2,parts=parts,members=rows),indent=2)+"\n")
    print(name,len(main),len(replay),len(parts),len(b),sha(b))
if __name__=="__main__":main()
