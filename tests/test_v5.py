import unittest
import numpy as np
from benchmark.diagnostic_v4 import adjacency,operator
from benchmark.diagnostic_v5 import feature_measures,label_measure,uniform_edges,heterogeneous,decompose
from benchmark.mlp_v5 import fast_f1
from sklearn.metrics import f1_score

class V5Tests(unittest.TestCase):
    def setUp(self):
        self.a=adjacency(np.array([[0,1],[1,2],[2,3],[0,3]]),5)
        self.x=np.array([[1,2],[0,4],[4,3],[3,1],[2,3]],dtype=np.float32)

    def test_luan_measures_match_dense_pair_calculations(self):
        n=len(self.x); p=operator(self.a).toarray()
        v=np.sum((self.x-p@self.x)**2)/(2*np.sum(self.x**2))
        dist=np.sum((self.x[:,None]-self.x[None,:])**2,axis=2)
        e=self.a.toarray().astype(bool);non=~e & ~np.eye(n,dtype=bool)
        expected=dist[e].mean()/(dist[e].mean()+dist[non].mean())
        z=feature_measures(self.a,self.x,chunk=1)
        np.testing.assert_allclose(z,[v,expected],rtol=1e-6)

    def test_label_nsv_uses_only_supplied_labels(self):
        ids=np.array([0,1,2,4]);y=np.array([0,0,1,1])
        a=self.a[ids][:,ids].toarray().astype(bool);non=~a&~np.eye(4,dtype=bool)
        z=y[:,None]!=y[None,:];expected=z[a].mean()/(z[a].mean()+z[non].mean())
        self.assertAlmostEqual(label_measure(self.a,ids,y)[0],expected)
        self.assertEqual(label_measure(self.a,[0,4],[0,1]),(None,0))

    def test_uniform_null_simple_deterministic_count(self):
        b,info=uniform_edges(self.a,13);c,info2=uniform_edges(self.a,13)
        self.assertEqual(b.nnz,self.a.nnz)
        self.assertEqual((b!=c).nnz,0);self.assertEqual(info,info2)
        self.assertEqual((b!=b.T).nnz,0);self.assertEqual(b.diagonal().sum(),0)

    def test_heterogeneous_fixture(self):
        x,y,a=heterogeneous(.8,2,18,101);xx,yy,b=heterogeneous(.8,2,18,101)
        np.testing.assert_array_equal(x,xx);np.testing.assert_array_equal(y,yy)
        self.assertEqual((a!=b).nnz,0)
        self.assertEqual(a.shape,(480,480));self.assertEqual(a.diagonal().sum(),0)

    def test_decomposition(self):
        b,e,l=decompose(.7,.6,[.2,.3])
        self.assertAlmostEqual(e,b+l)
        self.assertLess(b,0);self.assertGreater(e,0)

    def test_macro_f1_checkpoint(self):
        y=np.array([0,0,1,1,2,2]);p=np.array([0,1,1,1,0,0])
        self.assertAlmostEqual(fast_f1(y,p,3),f1_score(y,p,labels=[0,1,2],average="macro",zero_division=0))

if __name__=="__main__":unittest.main()
