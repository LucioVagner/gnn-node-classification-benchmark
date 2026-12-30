"""Restore the exact compressed records; verify parts, archive, and members."""
import argparse,hashlib,io,json,zipfile
from pathlib import Path,PurePosixPath
def sha(b):return hashlib.sha256(b).hexdigest()
def restore(block,root=Path(".")):
    p=root/"archive"/f"v6-{block}.manifest.json";m=json.loads(p.read_text())
    parts=[]
    for part in m["parts"]:
        name=part["name"];assert PurePosixPath(name).name==name
        b=(p.parent/name).read_bytes();assert len(b)==part["bytes"] and sha(b)==part["sha256"];parts.append(b)
    data=b"".join(parts);assert sha(data)==m["archive_sha256"]
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        assert len(z.namelist())==len(m["members"]) and set(z.namelist())=={v["path"] for v in m["members"]}
        for r in m["members"]:
            path=PurePosixPath(r["path"]);assert not path.is_absolute() and ".." not in path.parts
            assert len(path.parts)==3 and path.parts[0]=="results" and path.parts[1] in ("v6_theory","v6_official","v6_author") and str(path).endswith(".json.gz")
            b=z.read(str(path));assert len(b)==r["bytes"] and sha(b)==r["sha256"]
            dst=root/str(path);dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():assert sha(dst.read_bytes())==r["sha256"],f"Refusing to overwrite {dst}"
            else:dst.write_bytes(b)
    print("restored and verified",block,len(m["members"]))
def main():
    p=argparse.ArgumentParser();p.add_argument("--block",choices=("theory","official","both"),default="both");a=p.parse_args()
    for b in (("theory","official") if a.block=="both" else (a.block,)):restore(b)
if __name__=="__main__":main()
