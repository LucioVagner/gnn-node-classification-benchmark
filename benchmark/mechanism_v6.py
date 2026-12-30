"""Conditional prototype accuracy for independent isotropic Gaussian node features."""
from __future__ import annotations
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss

def conditional(W,y,delta,quadrature=64):
    """For fixed W and labels, X_i=delta*e_yi+N(0,I); classifier argmax WX.
    Accuracy uses independent coordinates conditional on W (not independent nodes).
    """
    n=len(y);K=int(y.max())+1
    mass=W@np.eye(K)[y]
    rms=np.sqrt(np.asarray(W.multiply(W).sum(1)).ravel())
    if (rms<=0).any():raise ValueError("zero row")
    total=np.asarray(W.sum(1)).ravel()
    q=mass[np.arange(n),y]/total
    neff=(total/rms)**2
    dif=(mass[np.arange(n),y,None]-mass)/rms[:,None]
    others=np.arange(K)[None,:]!=y[:,None]
    margins=dif[others].reshape(n,K-1)
    if K==2:prob=ndtr(delta*margins[:,0]/np.sqrt(2))
    else:
        z,w=hermgauss(quadrature)
        prob=np.prod(ndtr(np.sqrt(2)*z[None,:,None]+delta*margins[:,None,:]),axis=2)@w/np.sqrt(np.pi)
    return prob,q,neff,margins

def monte_carlo(W,y,delta,noise):
    """noise shape (nodes, replicate, class), shared by all graph conditions."""
    n,R,K=noise.shape
    z=noise.copy()
    z[np.arange(n),:,y]+=delta
    pred=(W@z.reshape(n,-1)).reshape(n,R,K).argmax(2)
    return np.mean(pred==y[:,None],axis=0)

def regular_binary_example():
    """Two explicit 3-regular simple graphs, same eight nodes and labels.
    The control is a constructed degree-preserving alternative, not a null-ensemble mean.
    """
    from benchmark.diagnostic_v4 import adjacency
    y=np.repeat([0,1],4)
    within_cycles=[(b+i,b+(i+1)%4) for b in (0,4) for i in range(4)]
    cross_match=[(i,4+i) for i in range(4)]
    within_match=[(0,1),(2,3),(4,5),(6,7)]
    cross_cycle=[(i,4+i) for i in range(4)]+[(i,4+(i+1)%4) for i in range(4)]
    return y,adjacency(np.array(within_cycles+cross_match),8),adjacency(np.array(within_match+cross_cycle),8)
