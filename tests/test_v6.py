"""Mechanistic conditions and source/partition invariant checks without downloads."""
import unittest
import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr
from benchmark.mechanism_v6 import conditional,monte_carlo,regular_binary_example
from benchmark.diagnostic_v4 import operator

class MechanismTest(unittest.TestCase):
    def test_raw_binary(self):
        y=np.array([0,0,1,1]);d=1.7
        p,q,n,m=conditional(sp.eye(4,format="csr"),y,d)
        np.testing.assert_allclose(p,ndtr(d/np.sqrt(2)),atol=1e-12)
        np.testing.assert_allclose(q,1.);np.testing.assert_allclose(n,1.)
    def test_binary_margin(self):
        y=np.array([0,0,1,1])
        W=sp.csr_matrix([[1,2,0,1],[1,1,1,1],[1,0,1,1],[1,1,1,4]],dtype=float)
        p,q,n,m=conditional(W,y,.9)
        np.testing.assert_allclose(m[:,0],(2*q-1)*np.sqrt(n))
        np.testing.assert_allclose(p,ndtr(.9*(2*q-1)*np.sqrt(n)/np.sqrt(2)))
    def test_regular_construction(self):
        y,g,b=regular_binary_example()
        np.testing.assert_array_equal(np.diff(g.indptr),3)
        np.testing.assert_array_equal(np.diff(b.indptr),3)
        P=operator(g);Q=operator(b)
        a=conditional(sp.eye(8,format="csr"),y,2)[0]
        o=conditional(P@P,y,2)[0];n=conditional(Q@Q,y,2)[0]
        self.assertTrue(np.all(a>o));self.assertTrue(np.all(o>n))
        np.testing.assert_allclose(n,.5,atol=1e-12)
    def test_multiclass_monte_carlo(self):
        y=np.array([0,1,2,0,1,2])
        W=sp.csr_matrix(np.eye(6)+.3*np.roll(np.eye(6),1,axis=1))
        p,*_=conditional(W,y,1.3)
        mc=monte_carlo(W,y,1.3,np.random.default_rng(51).normal(size=(6,15000,3)))
        self.assertLess(abs(p.mean()-mc.mean()),.015)
    def test_scale_invariance(self):
        y=np.array([0,1,2]);W=sp.csr_matrix([[1,2,3],[1,4,2],[3,2,1]],dtype=float)
        a=conditional(W,y,1.0)[0];b=conditional(sp.diags([10,.03,2.])@W,y,1.0)[0]
        np.testing.assert_allclose(a,b,atol=1e-12)
if __name__=="__main__":unittest.main()
