import unittest
import numpy as np
from benchmark.diagnostic_v4 import synthetic, rewired, splits, select, REP, operator
class V4Tests(unittest.TestCase):
    def test_nested_and_disjoint(self):
        _,y,_=synthetic(.8,2.,6,123);m=splits(y,4101,300)
        a,b=m[(5,5)],m[(20,10)]
        self.assertTrue(set(a[0])<=set(b[0]) and set(a[1])<=set(b[1]))
        np.testing.assert_array_equal(a[2],b[2])
        for tr,va,te in m.values():
            self.assertFalse(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    def test_rewire_degree_deterministic(self):
        _,_,a=synthetic(.1,.3,6,123);b,meta=rewired(a,7301);c,_=rewired(a,7301)
        np.testing.assert_array_equal(np.diff(a.indptr),np.diff(b.indptr));self.assertEqual((b!=c).nnz,0)
        self.assertEqual((b!=b.T).nnz,0);self.assertEqual(b.diagonal().sum(),0);self.assertEqual(meta["accepted"],a.nnz//2*5)
    def test_selection_uses_only_validation(self):
        orig={k:dict(val_f1=v,test_f1=0) for k,v in zip(REP,[.5,.7,.6,.4])}
        null=[{k:dict(val_f1=v,test_f1=0) for k,v in zip(REP[1:],[.8,.2,.1])} for _ in range(4)]
        p=select(orig,null);self.assertEqual(p["validation"],"Hop1");self.assertEqual(p["gate75"],"Hop2")
        for r in orig.values():r["test_f1"]=1
        self.assertEqual(select(orig,null),p)
    def test_synthetic_seed_reproducibility(self):
        x,y,a=synthetic(.8,2.,18,42);x2,y2,a2=synthetic(.8,2.,18,42)
        np.testing.assert_array_equal(x,x2);np.testing.assert_array_equal(y,y2);self.assertEqual((a!=a2).nnz,0)
if __name__=="__main__":unittest.main()
