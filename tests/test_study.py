import unittest
import numpy as np

try:
    import torch
    from torch_geometric.nn import GCNConv, SAGEConv
    from scripts.run_study import adjacency, operators, rewire, torch_sparse, EncodedGraph, walk_embeddings
    from benchmark.data import low_label_masks
    HAVE_STUDY = True
except ImportError:
    HAVE_STUDY = False


@unittest.skipUnless(HAVE_STUDY, "Install study dependencies to run reference tests")
class StudyTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        rng=np.random.default_rng(42)
        self.n=16
        self.edges=np.array([(i,(i+1)%self.n) for i in range(self.n)]+
                            [(i,(i+3)%self.n) for i in range(self.n)]).T
        self.a=adjacency(self.edges,self.n)
        self.x=torch.from_numpy(rng.normal(size=(self.n,5)).astype(np.float32))

    def test_degree_preserving_rewire(self):
        b,info=rewire(self.a,42,5)
        c,info2=rewire(self.a,42,5)
        np.testing.assert_array_equal(np.diff(b.indptr),np.diff(self.a.indptr))
        self.assertEqual((b!=b.T).nnz,0)
        self.assertEqual(b.diagonal().sum(),0)
        self.assertTrue((b!=c).nnz==0)
        self.assertEqual(info,info2)
        self.assertEqual(info["accepted"],self.a.nnz//2*5)

    def test_gcn_matches_reference(self):
        g,_=operators(self.a)
        r,c=self.a.nonzero()
        edge=torch.tensor(np.stack((r,c)),dtype=torch.long)
        m=EncodedGraph("GCN",5,3,4).eval()
        l1,l2=GCNConv(5,4),GCNConv(4,3)
        with torch.no_grad():
            for ref,impl in ((l1,m.lin1),(l2,m.lin2)):
                ref.lin.weight.copy_(impl.weight)
                ref.bias.copy_(impl.bias)
        actual=m(self.x,torch.from_numpy(g@self.x.numpy()),torch_sparse(g))
        expected=l2(l1(self.x,edge).relu(),edge)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(m.lin1.weight.grad,l1.lin.weight.grad,atol=1e-5,rtol=1e-5)

    def test_graphsage_matches_reference(self):
        _,s=operators(self.a)
        r,c=self.a.nonzero()
        edge=torch.tensor(np.stack((r,c)),dtype=torch.long)
        m=EncodedGraph("GraphSAGE",5,3,4).eval()
        l1,l2=SAGEConv(5,4),SAGEConv(4,3)
        with torch.no_grad():
            for ref,impl,root in ((l1,m.lin1,m.root1),(l2,m.lin2,m.root2)):
                ref.lin_l.weight.copy_(impl.weight)
                ref.lin_l.bias.copy_(impl.bias)
                ref.lin_r.weight.copy_(root.weight)
        actual=m(self.x,torch.from_numpy(s@self.x.numpy()),torch_sparse(s))
        expected=l2(l1(self.x,edge).relu(),edge)
        torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-5)
        actual.sum().backward()
        expected.sum().backward()
        torch.testing.assert_close(m.root1.weight.grad,l1.lin_r.weight.grad,atol=1e-5,rtol=1e-5)

    def test_walk_embedding_isolate_and_repeatability(self):
        a=adjacency(np.array([[0,1,2],[1,2,3]]),5)
        first=walk_embeddings(a)
        second=walk_embeddings(a)
        self.assertEqual(first.shape,(5,64))
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first[-1],np.zeros(64))
        np.testing.assert_array_equal(first,second)

    def test_label_eligibility_and_nested_masks(self):
        y=np.concatenate((np.repeat(np.arange(3),60),np.full(10,-1)))
        small=low_label_masks(y,42,5,30,30)
        big=low_label_masks(y,42,20,30,30)
        self.assertTrue(np.all(small[0]<=big[0]))
        for i in (1,2):
            np.testing.assert_array_equal(small[i],big[i])
        self.assertFalse(any(m[-10:].any() for m in big))

if __name__=="__main__":
    unittest.main()
