"""Run the locked matched-label study; use one independent process per graph."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import platform
import time
import warnings
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from gensim.models import Word2Vec
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark.data import DATASETS, graph_statistics, load_dataset, low_label_masks, mask_hash
from benchmark.models import metrics, set_seed
from benchmark.walks import stable_hash

SEED = 42
SPLITS = tuple(range(2027, 2032))
PRIMARY = ("Features-LogReg", "Features-RF", "MLP", "GCN", "GraphSAGE", "SGC-LogReg",
           "Walk-RF", "Fusion-RF", "GCN-Rewired", "SGC-Rewired")
SENSITIVITY = ("MLP", "GCN", "SGC-LogReg")
CONFIG = dict(hidden=32, dropout=0.5, lr=0.01, weight_decay=5e-4, max_epochs=150, patience=20)

def adjacency(edge_index, n):
    src, dst = np.asarray(edge_index)
    a = sp.csr_matrix((np.ones(src.size, dtype=np.float32), (src, dst)), shape=(n,n))
    a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)
    a.sort_indices()
    return a

def operators(a):
    loop = a + sp.eye(a.shape[0], dtype=np.float32, format="csr")
    d = sp.diags(1/np.sqrt(np.asarray(loop.sum(axis=1)).ravel()), dtype=np.float32)
    gcn = (d @ loop @ d).tocsr()
    degrees = np.asarray(a.sum(axis=1)).ravel()
    inv = np.divide(1, degrees, out=np.zeros_like(degrees), where=degrees>0)
    return gcn, (sp.diags(inv, dtype=np.float32) @ a).tocsr()

def rewire(a, seed=SEED, multiplier=5):
    r, c = sp.triu(a, k=1).nonzero()
    edges = list(zip(r.tolist(), c.tolist()))
    edge_set = set(edges)
    rng = np.random.default_rng(seed)
    target = len(edges)*multiplier
    accepted = attempts = 0
    while accepted < target and attempts < target*30:
        i, j = rng.integers(len(edges), size=2)
        attempts += 1
        u,v = edges[i]; w,z = edges[j]
        if len({u,v,w,z}) != 4:
            continue
        if rng.integers(2):
            w,z = z,w
        e1,e2 = tuple(sorted((u,z))), tuple(sorted((w,v)))
        if e1 in edge_set or e2 in edge_set:
            continue
        edge_set.remove(edges[i]); edge_set.remove(edges[j])
        edges[i], edges[j] = e1,e2
        edge_set.add(e1); edge_set.add(e2)
        accepted += 1
    if accepted != target:
        raise RuntimeError(f"Rewiring incomplete: {accepted}/{target}")
    src,dst = np.array(edges).T
    b = adjacency(np.stack((src,dst)), a.shape[0])
    assert np.array_equal(np.diff(a.indptr), np.diff(b.indptr))
    overlap = float(a.multiply(b).nnz/a.nnz)
    return b, dict(accepted=accepted, attempts=attempts, edge_overlap=overlap)

def walk_embeddings(a):
    """Generate fixed uniform walks in vectorized batches, omitting isolated tails."""
    rng = np.random.default_rng(SEED)
    deg = np.diff(a.indptr)
    paths = []
    for _ in range(5):
        current = rng.permutation(a.shape[0])
        path = [current.copy()]
        for _ in range(19):
            valid = deg[current] > 0
            nxt = current.copy()
            offsets = (rng.random(valid.sum()) * deg[current[valid]]).astype(np.int64)
            nxt[valid] = a.indices[a.indptr[current[valid]]+offsets]
            current = nxt
            path.append(current.copy())
        paths.append(np.stack(path, axis=1))
    walk_array = np.concatenate(paths).astype(np.int32)
    vocab = [str(i) for i in range(a.shape[0])]
    class Corpus:
        def __iter__(self):
            for row in walk_array:
                if deg[row[0]] == 0:
                    yield [vocab[row[0]]]
                else:
                    yield [vocab[i] for i in row]
    model = Word2Vec(sentences=Corpus(), vector_size=64, window=10, min_count=1, sg=1,
                     negative=5, workers=1, epochs=3, seed=SEED, hashfxn=stable_hash)
    return np.stack([model.wv[vocab[i]] if deg[i] else np.zeros(64,np.float32)
                     for i in range(a.shape[0])]).astype(np.float32)

def torch_sparse(a):
    a = a.tocsr()
    return torch.sparse_csr_tensor(a.indptr.astype(np.int64), a.indices.astype(np.int64),
                                   a.data.astype(np.float32), size=a.shape)

class EncodedGraph(torch.nn.Module):
    """Exact two-layer GCN or mean GraphSAGE; precompute the fixed first input aggregation."""
    def __init__(self, kind, features, classes, hidden=32, dropout=0.5):
        super().__init__()
        self.kind = kind
        self.dropout = dropout
        self.lin1 = torch.nn.Linear(features, hidden)
        self.lin2 = torch.nn.Linear(hidden, classes)
        if kind == "GraphSAGE":
            self.root1 = torch.nn.Linear(features, hidden, bias=False)
            self.root2 = torch.nn.Linear(hidden, classes, bias=False)

    def forward(self, x, propagated=None, op=None):
        if self.kind == "MLP":
            h = self.lin1(x)
        elif self.kind == "GraphSAGE":
            h = self.lin1(propagated) + self.root1(x)
        else:
            h = self.lin1(propagated)
        h = torch.nn.functional.dropout(torch.relu(h), self.dropout, self.training)
        if self.kind == "MLP":
            return self.lin2(h)
        if self.kind == "GraphSAGE":
            return self.lin2(torch.sparse.mm(op,h)) + self.root2(h)
        return self.lin2(torch.sparse.mm(op,h))

def neural_predict(name, x, propagated, op, y, masks, model_seed=SEED, config=None):
    config = CONFIG if config is None else config
    set_seed(model_seed)
    kind = "GCN" if name == "GCN-Rewired" else name
    model = EncodedGraph(kind, x.shape[1], int(y.max())+1, config["hidden"], config["dropout"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    tr, va, te = (torch.from_numpy(np.flatnonzero(m)) for m in masks)
    labels = torch.as_tensor(y)
    best_loss, best_epoch, best = float("inf"), 0, None
    for epoch in range(1, config["max_epochs"]+1):
        model.train()
        optimizer.zero_grad()
        pred = model(x[tr]) if kind == "MLP" else model(x, propagated, op)[tr]
        loss = torch.nn.functional.cross_entropy(pred, labels[tr])
        loss.backward()
        optimizer.step()
        model.eval()
        with torch.no_grad():
            pred = model(x[va]) if kind == "MLP" else model(x, propagated, op)[va]
            loss = float(torch.nn.functional.cross_entropy(pred, labels[va]))
        if loss < best_loss:
            best_loss, best_epoch, best = loss, epoch, copy.deepcopy(model.state_dict())
        if epoch-best_epoch >= config["patience"]:
            break
    if best is None:
        raise RuntimeError("No finite validation checkpoint")
    model.load_state_dict(best)
    model.eval()
    with torch.no_grad():
        pred = model(x[te]) if kind == "MLP" else model(x, propagated, op)[te]
    return pred.argmax(1).numpy(), dict(best_epoch=best_epoch, epochs_executed=epoch, validation_loss=best_loss)

def classical_predict(name, x, y, masks):
    tr,_,te = masks
    if name.endswith("-RF"):
        clf = RandomForestClassifier(n_estimators=150, max_depth=20, random_state=SEED, n_jobs=1)
    else:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000, random_state=SEED))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        clf.fit(x[tr],y[tr])
    pred = clf.predict(x[te])
    return pred, dict(convergence_warnings=sum(issubclass(w.category,ConvergenceWarning) for w in caught))

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",choices=DATASETS,required=True)
    ap.add_argument("--data",type=Path,default=Path("data"))
    ap.add_argument("--output",type=Path,default=Path("results/study"))
    ap.add_argument("--sensitivity",action="store_true")
    args=ap.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out=args.output/args.dataset
    out.mkdir(parents=True,exist_ok=True)
    print("LOAD",args.dataset,flush=True)
    data=load_dataset(args.dataset,args.data)
    x=data.x.numpy().astype(np.float32,copy=False)
    y=data.y.numpy()
    a=adjacency(data.edge_index.numpy(),len(y))
    prep={}
    t=time.perf_counter(); g, s = operators(a); gx=g@x; sx=s@x; sg=g@gx
    prep["original_operators_and_features_seconds"]=time.perf_counter()-t
    t=time.perf_counter(); b, rewiring=rewire(a); gr,_=operators(b); grx=gr@x; sgr=gr@grx
    prep["rewiring_and_features_seconds"]=time.perf_counter()-t
    t=time.perf_counter(); walk=walk_embeddings(a); fusion=np.concatenate((x,walk),axis=1)
    prep["walk_and_fusion_seconds"]=time.perf_counter()-t
    raw_paths=sorted((args.data/args.dataset).glob("**/raw/*"))
    import sklearn, scipy, gensim, torch_geometric
    meta=dict(dataset=args.dataset, graph=graph_statistics(data), rewiring=rewiring, preprocessing=prep,
              raw_sha256={p.name:sha256(p) for p in raw_paths if p.is_file()},
              versions=dict(python=platform.python_version(),torch=torch.__version__,pyg=torch_geometric.__version__,
                  numpy=np.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,gensim=gensim.__version__),
              neural_config=CONFIG, seeds=list(SPLITS), model_seed=SEED, threads=1,
              environment=dict(platform=platform.platform(), processor=platform.processor(),cpu_count=os.cpu_count()))
    (out/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("PREPARED",args.dataset,prep,flush=True)
    xt=torch.from_numpy(x)
    neural={
        "MLP":(None,None), "GCN":(torch.from_numpy(gx),torch_sparse(g)),
        "GraphSAGE":(torch.from_numpy(sx),torch_sparse(s)),
        "GCN-Rewired":(torch.from_numpy(grx),torch_sparse(gr))}
    classical={"Features-LogReg":x,"Features-RF":x,"SGC-LogReg":sg,"SGC-Rewired":sgr,
               "Walk-RF":walk,"Fusion-RF":fusion}
    expected=[(seed,20,name) for seed in SPLITS for name in PRIMARY]
    if args.sensitivity:
        expected += [(seed,budget,name) for budget in (5,50) for seed in SPLITS[:3] for name in SENSITIVITY]
    for seed,budget,name in expected:
        path=out/f"{seed}_{budget}_{name}.json"
        pred_path=path.with_suffix(".npz")
        if path.exists() and pred_path.exists():
            continue
        masks=low_label_masks(y,seed,budget)
        t=time.perf_counter()
        if name in neural:
            pred, info=neural_predict(name,xt,*neural[name],y,masks)
        else:
            pred,info=classical_predict(name,classical[name],y,masks)
        row=dict(dataset=args.dataset,split_seed=seed,labels_per_class=budget,model=name,model_seed=SEED,
                 mask_hash=mask_hash(masks),n_train=int(masks[0].sum()),n_val=int(masks[1].sum()),
                 n_test=int(masks[2].sum()),**metrics(y[masks[2]],pred,np.unique(y[y>=0])),
                 elapsed_seconds=time.perf_counter()-t,**info)
        np.savez_compressed(pred_path,train=np.flatnonzero(masks[0]),val=np.flatnonzero(masks[1]),
                            test=np.flatnonzero(masks[2]),truth=y[masks[2]],prediction=pred)
        path.write_text(json.dumps(row,indent=2))
        print("DONE",args.dataset,seed,budget,name,round(row["accuracy"],4),round(row["macro_f1"],4),round(row["elapsed_seconds"],2),flush=True)
    print("COMPLETE",args.dataset,len(expected),flush=True)

if __name__=="__main__":
    main()
