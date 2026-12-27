"""Verify and restore previous run records from the archived parts."""
import hashlib,json,zipfile,io
from pathlib import Path
def main():
    root=Path("archive");manifest=json.loads((root/"v3-parts.json").read_text())
    chunks=[]
    for p in manifest["parts"]:
        b=(root/p["filename"]).read_bytes()
        assert len(b)==p["size"] and hashlib.sha256(b).hexdigest()==p["sha256"],p["filename"]
        chunks.append(b)
    content=b"".join(chunks);assert hashlib.sha256(content).hexdigest()==manifest["sha256"]
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        assert z.testzip() is None
        for info in z.infolist():
            target=Path(info.filename)
            if target.is_absolute() or '..' in target.parts:raise ValueError("unsafe ZIP path")
            raw=z.read(info)
            if target.exists():
                if target.read_bytes()!=raw:raise ValueError(f"Refusing to replace existing {target}")
            else:
                target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
        print("Restored",len(z.infolist()),"archived V3 files")
if __name__=="__main__":main()
