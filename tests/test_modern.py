import unittest
import torch
from benchmark.modern import global_attention, polynomial, construct

class ModernArchitectureTests(unittest.TestCase):
    def test_sgformer_linear_equals_dense(self):
        torch.manual_seed(4)
        q,k,v=[torch.randn(9,4,dtype=torch.float64) for _ in range(3)]
        w=torch.eye(9,dtype=q.dtype)+(q/q.norm())@(k/k.norm()).T/9
        expected=(w@v)/w.sum(1,keepdim=True)
        torch.testing.assert_close(global_attention(q,k,v),expected)

    def test_gpr_polynomial_equals_dense(self):
        torch.manual_seed(5)
        p=torch.rand(7,7)
        p=p/p.sum(1,keepdim=True)
        x=torch.randn(7,3)
        coeff=torch.tensor([.3,-.2,.9])
        torch.testing.assert_close(polynomial(x,p.to_sparse_csr(),coeff),
                                   coeff[0]*x+coeff[1]*p@x+coeff[2]*p@p@x)

    def test_shapes_and_gradients(self):
        for name in ["c-IGNN","GPR-GNN","SGFormer"]:
            with self.subTest(name=name):
                torch.manual_seed(42)
                p=torch.rand(8,8); p=p/p.sum(1,keepdim=True)
                x=torch.randn(8,5); hops=[x]
                for _ in range(3): hops.append(p@hops[-1])
                m=construct(name,5,3,{"hidden":4,"dropout":.25})
                y=m(x,p.to_sparse_csr(),hops,torch.tensor([1,3,5]))
                self.assertTrue(y.shape==(3,3) and y.isfinite().all())
                y.sum().backward()
                self.assertTrue(all(t.grad is not None and t.grad.isfinite().all() for t in m.parameters()))
                m.eval()
                with torch.no_grad():
                    torch.testing.assert_close(m(x,p.to_sparse_csr(),hops,torch.tensor([1,3,5])),
                                               m(x,p.to_sparse_csr(),hops)[[1,3,5]])
