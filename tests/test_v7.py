import unittest
import numpy as np
from benchmark.neural_v7 import candidate_winner,MLP_PROFILES,AUTHOR_PROFILES,SEEDS
from benchmark.mlp_v5 import PROFILES
from benchmark.upstream_v6 import PROFILES as OLD
from scripts.run_v7 import PAIRS,conditions
from scripts.analyze_v7 import audit_record
from scripts.replay_v7 import compare
class TestV7(unittest.TestCase):
    def test_panel(self):
        self.assertEqual(len(PAIRS),17)
        self.assertEqual(sum(len(conditions(m))*(len(MLP_PROFILES) if m=="MLP" else len(AUTHOR_PROFILES))*len(SEEDS) for g,m in PAIRS),2490)
    def test_nested_profiles(self):
        self.assertEqual(MLP_PROFILES[:len(PROFILES)],PROFILES)
        self.assertEqual(AUTHOR_PROFILES[:len(OLD)],OLD)
        self.assertEqual(len(set(SEEDS)),5)
    def test_validation_only(self):
        candidates=[dict(val_f1=.3,val_ce=.2,test_f1=1.),dict(val_f1=.3,val_ce=.1,test_f1=.0),dict(val_f1=.4,val_ce=.8,test_f1=.1)]
        self.assertEqual(candidate_winner(candidates,2),1)
        self.assertEqual(candidate_winner(candidates),2)
        self.assertEqual(candidate_winner([candidates[1],candidates[1]]),0)
    def test_fixture_compare(self):
        compare({"score":.5,"fit_seconds":1.},{"score":.5+1e-9,"fit_seconds":200.})
        with self.assertRaises(AssertionError):compare({"pred":[0,1]},{"pred":[1,1]})
    def test_audit_catches_forged_score(self):
        cls=np.array([0,1]);labels=np.array([0,1])
        cs=[dict(hidden=h,dropout=d,lr=lr,val_f1=1.,val_ce=.25,epoch=1,epochs=1,params=4,val_pred=[0,1]) for h,d,lr in AUTHOR_PROFILES]
        q=dict(candidate_index=0,val_f1=1.,val_ce=.25,val_pred=[0,1],test_pred=[0,1],test_f1=1.,accuracy=1.)
        r=dict(init_seed=42,candidates=cs,restricted=q.copy(),expanded=q.copy())
        audit_record(r,labels,labels,cls,"GPR-GNN",42)
        r["expanded"]["test_f1"]=.7
        with self.assertRaises(AssertionError):audit_record(r,labels,labels,cls,"GPR-GNN",42)
if __name__=="__main__":unittest.main()
