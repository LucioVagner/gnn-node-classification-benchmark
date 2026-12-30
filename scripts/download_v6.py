"""Fetch and verify exact public dataset files for the V6 extension."""
import argparse,hashlib,json,urllib.request,concurrent.futures
from pathlib import Path
GEOM="graphdml-uiuc-jlu/geom-gcn"
GREV="1124af17444d7fd09686504ec46caa3f39f4f632"
YAND="yandex-research/heterophilous-graphs"
YREV="a431395582e929d88271309716bea4fe24ce6318"
ITEMS=[
(GEOM,GREV,"new_data/film/out1_graph_edges.txt","film_edges.txt","e92133d8897d729073080850c2136729936d6c18",323820),
(GEOM,GREV,"new_data/film/out1_node_feature_label.txt","film_nodes.txt","35e53e3159154985ea335e133cd44475868f2f5c",207718),
(GEOM,GREV,"new_data/texas/out1_graph_edges.txt","texas_edges.txt","f47b4a0405222a66eaf8876444d1d2c45203fd7a",2172),
(GEOM,GREV,"new_data/texas/out1_node_feature_label.txt","texas_nodes.txt","b24f9e51ebfc1e3a975fd8be5310684af08fea7d",624308),
(YAND,YREV,"data/chameleon_filtered.npz","chameleon_filtered.npz","90a5725f5f5b4f4a9a02ded8595f86e2969b82ee",58924)]
for ds,items in [("film",[("e33c41a0991c23a8111bb633676e91e4967862a4",4214),("31b745751814c2c15ca02567799fc1ae9e5216e1",4231),("2d2085d8bd2057683e944cf0a245cbc91077844e",4224)]),("texas",[("e6a723f1fcf27681c88c12a2c905ff6d2e47cf92",698),("c0fb2a0fe2aee8994a5931c813e2f7a6abe3de7e",701),("8d3763e7db4ec5efbcdd0438b8bac80756bd27d9",756)])]:
    for i,(sha,size) in enumerate(items):
        ITEMS.append((GEOM,GREV,f"splits/{ds}_split_0.6_0.2_{i}.npz",f"{ds}_split{i}.npz",sha,size))
def fetch(item,dest):
    repo,rev,path,name,sha,size=item
    url=f"https://raw.githubusercontent.com/{repo}/{rev}/{path}"
    f=dest/name
    if not f.exists():f.write_bytes(urllib.request.urlopen(url,timeout=90).read())
    b=f.read_bytes();assert len(b)==size and hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==sha,name
    print("verified",name,flush=True)
    return dict(repo=repo,revision=rev,path=path,filename=name,url=url,bytes=len(b),git_blob=sha,sha256=hashlib.sha256(b).hexdigest())
def main():
    p=argparse.ArgumentParser();p.add_argument("--dest",type=Path,default=Path("data-extra-v6"));p.add_argument("--manifest",type=Path,default=Path("data_v6_manifest.json"));a=p.parse_args();a.dest.mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex: r=list(ex.map(lambda i:fetch(i,a.dest),ITEMS))
    if a.manifest.exists():assert json.loads(a.manifest.read_text())==r
    else:a.manifest.write_text(json.dumps(r,indent=2)+"\n")
if __name__=="__main__":main()
