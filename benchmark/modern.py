"""Compact, paper-equation architecture implementations for a matched CPU study."""
import torch
from torch import nn
from torch.nn import functional as F


def polynomial(logits, operator, coefficients):
    value = logits
    result = coefficients[0] * value
    for coefficient in coefficients[1:]:
        value = torch.sparse.mm(operator, value)
        result = result + coefficient * value
    return result


def global_attention(q, k, v):
    """SGFormer Eq. (3), before residual mixing; no NxN matrix materialization."""
    q = q / q.norm().clamp_min(1e-12)
    k = k / k.norm().clamp_min(1e-12)
    n = q.shape[0]
    return (v + q @ (k.T @ v) / n) / (1 + q @ k.sum(0, keepdim=True).T / n)


class GPRGNN(nn.Module):
    """Chien et al. (2021): MLP then learnable signed GPR polynomial."""
    def __init__(self, features, classes, hidden, dropout, hops=5):
        super().__init__()
        self.first = nn.Linear(features, hidden)
        self.final = nn.Linear(hidden, classes)
        self.dropout = dropout
        a = 0.1
        values = [a * (1 - a)**k for k in range(hops)] + [(1-a)**hops]
        self.coefficients = nn.Parameter(torch.tensor(values, dtype=torch.float32))

    def forward(self, x, operator, _hops=None, ids=None):
        h = F.relu(self.first(F.dropout(x, self.dropout, self.training)))
        logits = self.final(F.dropout(h, self.dropout, self.training))
        value = polynomial(logits, operator, self.coefficients)
        return value if ids is None else value[ids]


class SGFormer(nn.Module):
    """Wu et al. (2023): compact Eq. 2–4 implementation, one attention head."""
    def __init__(self, features, classes, hidden, dropout):
        super().__init__()
        self.input = nn.Linear(features, hidden)
        self.q = nn.Linear(hidden, hidden)
        self.k = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, hidden)
        self.g1 = nn.Linear(hidden, hidden)
        self.g2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, classes)
        self.dropout = dropout

    def forward(self, x, operator, _hops=None, ids=None):
        z0 = F.dropout(F.relu(self.input(x)), self.dropout, self.training)
        global_z = 0.5 * global_attention(self.q(z0), self.k(z0), self.v(z0)) + 0.5 * z0
        graph = F.dropout(F.relu(self.g1(torch.sparse.mm(operator, z0))),
                          self.dropout, self.training)
        graph = self.g2(torch.sparse.mm(operator, graph))
        logits = self.out(0.5 * global_z + 0.5 * graph)
        return logits if ids is None else logits[ids]


class CIGNN(nn.Module):
    """Gu et al. (2025) c-IGNN: separate per-hop transformations, concatenation."""
    def __init__(self, features, classes, hidden, dropout, hops=3):
        super().__init__()
        self.transforms = nn.ModuleList(nn.Linear(features, hidden, bias=False)
                                        for _ in range(hops+1))
        self.mix = nn.Linear((hops+1)*hidden, hidden)
        self.out = nn.Linear(hidden, classes)
        self.dropout = dropout

    def forward(self, _x, _operator, hops, ids=None):
        h = torch.cat([F.relu(transform(value if ids is None else value[ids]))
                       for transform, value in zip(self.transforms, hops)], dim=-1)
        return self.out(F.dropout(F.relu(self.mix(h)), self.dropout, self.training))


def construct(model, features, classes, config):
    return {"GPR-GNN": GPRGNN, "SGFormer": SGFormer, "c-IGNN": CIGNN}[model](
        features, classes, config["hidden"], config["dropout"])
