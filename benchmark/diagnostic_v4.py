"""Prospectively specified representation selection with degree-preserving controls."""
from __future__ import annotations
import random
import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score
from sklearn.exceptions import ConvergenceWarning
import warnings

REP = ("Raw", "Hop1", "Hop2", "Concat")
BUDGETS = ((5, 5), (20, 10))
GRID = (.1, 1.)
NULL_REAL = tuple(range(7301, 7309))
NULL_SYN = tuple(range(7301, 7305))

def adjacency(edges, n):
    src, dst = np.asarray(edges, dtype=np.int64).T
    a = sp.csr_matrix((np.ones(len(src), dtype=np.float32), (src,dst)),shape=(n,n))
    a = a.maximum(a.T)
    a.setdiag(0); a.eliminate_zeros(); a.data[:] = 1.; a.sort_indices()
    return a

def operator(a):
    b=a+sp.eye(a.shape[0],dtype=np.float32,format="csr")
    d=sp.diags(1/np.sqrt(np.asarray(b.sum(1)).ravel()),dtype=np.float32)
    return (d@b@d).tocsr()

def rewired(a, seed, mult=5):
    r,c=sp.triu(a,k=1).nonzero()
    original=list(zip(r.tolist(),c.tolist())); edges=original.copy()
    edge_set=set(edges); rng=random.Random(seed); n=len(edges)
    target=n*mult; accepted=attempts=0
    while accepted<target and attempts<target*30:
        i,j=rng.randrange(n),rng.randrange(n); attempts+=1
        u,v=edges[i]; w,z=edges[j]
        if u==w or u==z or v==w or v==z: continue
        if rng.getrandbits(1): w,z=z,w
        e1=(u,z) if u<z else (z,u); e2=(w,v) if w<v else (v,w)
        if e1 in edge_set or e2 in edge_set: continue
        edge_set.remove(edges[i]);edge_set.remove(edges[j])
        edges[i],edges[j]=e1,e2;edge_set.add(e1);edge_set.add(e2);accepted+=1
    if accepted!=target: raise RuntimeError(f"Only {accepted}/{target} successful swaps")
    b=adjacency(np.array(edges),a.shape[0])
    assert np.array_equal(np.diff(a.indptr),np.diff(b.indptr))
    return b,{"seed":seed,"accepted":accepted,"attempts":attempts,"edge_overlap":len(set(original)&edge_set)/n}

def splits(y, seed, n_test):
    rng=np.random.default_rng(seed); classes=np.unique(y[y>=0])
    train=[];val=[];rest=[]
    for cls in classes:
        idx=rng.permutation(np.flatnonzero(y==cls))
        if len(idx)<30: raise ValueError(f"class {cls} has {len(idx)}")
        train.append(idx[:20]);val.append(idx[20:30]);rest.extend(idx[30:])
    test=rng.permutation(rest)[:n_test]
    if len(test)!=n_test: raise ValueError("Insufficient test pool")
    out={}
    for t,v in BUDGETS:
        tr=np.concatenate([x[:t] for x in train]);va=np.concatenate([x[:v] for x in val])
        assert not (set(tr)&set(va) or set(tr)&set(test) or set(va)&set(test))
        out[(t,v)]=(tr,va,test)
    return out

def f1(y,p,classes):
    return float(f1_score(y,p,labels=classes,average="macro",zero_division=0))

def fit_rep(parts, y, masks, classes):
    # Slice before building the potentially large concatenated feature matrix.
    tr,va,te=masks
    z=lambda ids: np.column_stack([p[ids] for p in parts]) if len(parts)>1 else parts[0][ids]
    sc=StandardScaler().fit(z(tr)); xt=sc.transform(z(tr)); xv=sc.transform(z(va)); xe=sc.transform(z(te))
    candidates=[]; best=None
    for c in GRID:
        model=LogisticRegression(C=c,max_iter=1000,random_state=42)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning); model.fit(xt,y[tr])
        pv=model.predict(xv); score=f1(y[va],pv,classes)
        candidates.append({"C":c,"val_f1":score,"warnings":sum(issubclass(w.category,ConvergenceWarning) for w in caught)})
        if best is None or score>best[0]:
            best=(score,pv,model,c)
    score,pv,model,c=best; pt=model.predict(xe)
    return dict(C=c,val_f1=score,test_f1=f1(y[te],pt,classes),accuracy=float(accuracy_score(y[te],pt)),
                val_pred=pv.tolist(),test_pred=pt.tolist(),candidates=candidates)

def select(orig, null, margin=.05):
    scores={k:orig[k]["val_f1"] for k in REP}
    choose=lambda names:max(names,key=scores.get)
    eligible=["Raw"]+[k for k in REP[1:] if scores[k]>scores["Raw"] and
                        scores[k]>np.quantile([r[k]["val_f1"] for r in null],.75)]
    margin_ok=["Raw"]+[k for k in REP[1:] if scores[k]>scores["Raw"]+margin]
    return dict(raw="Raw",hop1="Hop1",hop2="Hop2",concat="Concat",
                validation=choose(REP),gate75=choose(eligible),margin=choose(margin_ok))

def synthetic(h, signal, degree, seed, n=480):
    rng=np.random.default_rng(seed); y=np.repeat(np.arange(3),n//3); rng.shuffle(y)
    x=rng.normal(size=(n,16)).astype(np.float32); x[np.arange(n),y]+=signal
    r,c=np.triu_indices(n,1)
    prob=np.where(y[r]==y[c],degree*h/(n//3-1),degree*(1-h)/(n-n//3))
    mask=rng.random(len(prob))<prob
    return x,y,adjacency(np.column_stack([r[mask],c[mask]]),n)
