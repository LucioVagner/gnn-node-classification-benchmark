"""Label-aware diagnostics, a second null model, and fresh synthetic fixtures."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from benchmark.diagnostic_v4 import adjacency, operator, synthetic


def feature_measures(a, x, chunk=128):
    """Luan et al. (2024), Eqs. 3--5; exact sums, no dense NxN matrix."""
    n = len(x)
    degrees = np.asarray(a.sum(1)).ravel().astype(np.float64)
    m2 = int(a.nnz)
    p = operator(a).astype(np.float64)
    norm = variation = edge_energy = total = 0.
    for start in range(0, x.shape[1], chunk):
        z = np.asarray(x[:, start:start+chunk], dtype=np.float64, order="C")
        norm += float(np.sum(z*z))
        d = z - p @ z
        variation += float(np.sum(d*d))
        az = a @ z
        edge_energy += 2*float(np.dot(degrees, np.sum(z*z, axis=1))-np.sum(z*az))
        center = z-z.mean(axis=0)
        total += 2*n*float(np.sum(center*center))
    ntv = variation/(2*norm) if norm > 0 else None
    if m2 == 0 or n*(n-1)==m2 or total <= 0:
        return ntv, None
    e = max(0., edge_energy)/m2
    ne = max(0., total-edge_energy)/(n*(n-1)-m2)
    return ntv, e/(e+ne) if e+ne>0 else None


def label_measure(a, observed_ids, labels):
    """NSV of observed labels, restricted to the induced labeled graph."""
    ids=np.asarray(observed_ids,dtype=np.int64)
    y=np.asarray(labels)
    if len(ids)!=len(y) or len(np.unique(ids))!=len(ids):
        raise ValueError("Label IDs must be unique and match observed labels")
    b=a[ids][:,ids].tocsr()
    r,c=b.nonzero(); n=len(ids); m2=len(r)
    # Distances of one-hot class vectors: either 0 or 2; factor cancels.
    connected_different=int(np.count_nonzero(y[r]!=y[c]))
    cnt=np.unique(y,return_counts=True)[1]
    total_different=int(n*n-np.sum(cnt*cnt))
    nnon=n*(n-1)-m2
    if m2==0 or nnon==0: return None,m2//2
    e=connected_different/m2; ne=(total_different-connected_different)/nnon
    return (e/(e+ne) if e+ne>0 else None),m2//2


def uniform_edges(a, seed):
    """Uniform sample of m unordered distinct pairs of n nodes."""
    n=a.shape[0]; m=a.nnz//2; rng=np.random.default_rng(seed)
    starts=np.r_[0,np.cumsum(np.arange(n-1,0,-1,dtype=np.int64))]
    ranks=np.sort(rng.choice(int(starts[-1]),size=m,replace=False,shuffle=False))
    r=np.searchsorted(starts,ranks,side="right")-1
    c=r+1+ranks-starts[r]
    b=adjacency(np.column_stack((r,c)),n)
    assert b.nnz==a.nnz
    od=np.diff(a.indptr); nd=np.diff(b.indptr)
    return b,dict(seed=seed,edge_overlap=float(a.multiply(b).nnz/a.nnz),
                  degree_exact=bool(np.array_equal(od,nd)),degree_mae=float(np.abs(od-nd).mean()))


def heterogeneous(h, signal, degree, seed, n=480):
    rng=np.random.default_rng(seed)
    y=np.repeat(np.arange(3),n//3);rng.shuffle(y)
    x=rng.normal(size=(n,16)).astype(np.float32); x[np.arange(n),y]+=signal
    w=rng.uniform(.35,1.65,n)
    for c in np.unique(y):w[y==c]/=w[y==c].mean()
    r,c=np.triu_indices(n,1)
    prob=np.where(y[r]==y[c],degree*h/(n//3-1),degree*(1-h)/(n-n//3))*w[r]*w[c]
    z=rng.random(len(prob))<np.minimum(1.,prob)
    a=adjacency(np.column_stack([r[z],c[z]]),n)
    return x,y,a


def decompose(raw, observed, null):
    b=observed-raw
    e=observed-float(np.mean(null))
    l=raw-float(np.mean(null))
    return b,e,l
