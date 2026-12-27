from __future__ import annotations

import copy
import random

import numpy as np
from scipy.sparse import csr_matrix, diags
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .walks import learn_embeddings


NEURAL = ("GCN", "GraphSAGE", "MLP")
CLASSIFIERS = ("LogReg", "RF", "SVM", "HistGB", "XGB")
MODELS = NEURAL + ("SGC-LogReg",) + tuple(
    f"{source}-{clf}" for source in ("Features", "Node2Vec", "Combined")
    for clf in CLASSIFIERS
)


def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


def metrics(y, prediction, labels):
    return {
        "accuracy": float(accuracy_score(y, prediction)),
        "macro_f1": float(f1_score(y, prediction, labels=labels,
                                   average="macro", zero_division=0)),
    }


def candidate_configs(name, mode, max_epochs, patience, walks, walk_length, embedding_epochs):
    if name in NEURAL:
        base = dict(hidden=64, dropout=0.5, lr=0.01, weight_decay=5e-4,
                    max_epochs=max_epochs, patience=patience)
        if mode == "fixed":
            return [base]
        return [dict(base, lr=lr, dropout=dropout)
                for lr in (0.01, 0.005) for dropout in (0.5, 0.25)]
    clf = name.split("-")[-1]
    base = {
        "LogReg": {"C": 1.0},
        "RF": {"n_estimators": 300, "max_depth": 20},
        "SVM": {"C": 10.0, "gamma": "scale"},
        "HistGB": {"max_iter": 200, "learning_rate": 0.05, "max_depth": 10},
        "XGB": {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.05,
                "subsample": 0.9, "colsample_bytree": 0.9},
    }[clf]
    key, values = {
        "LogReg": ("C", (1.0, 0.1, 10.0, 100.0)),
        "RF": ("max_depth", (20, 8, 12, None)),
        "SVM": ("C", (10.0, 0.1, 1.0, 100.0)),
        "HistGB": ("max_depth", (10, 3, 5, 7)),
        "XGB": ("max_depth", (6, 2, 4, 8)),
    }[clf]
    if name.startswith(("Node2Vec-", "Combined-")):
        common = dict(dimension=64, walk_length=walk_length,
                      num_walks=walks, p=1.0, q=1.0, window=10,
                      embedding_epochs=embedding_epochs)
        if mode == "fixed":
            return [dict(base, **common)]
        return [dict(base, **common) | {key: v, "dimension": d}
                for v in values[:2] for d in (64, 32)]
    if name == "SGC-LogReg":
        if mode == "fixed":
            return [dict(base, steps=2)]
        return [dict(base, C=c, steps=k) for c in (1., 10.) for k in (1, 2)]
    return [base] if mode == "fixed" else [dict(base, **{key: val}) for val in values]


def make_classifier(name, cfg, seed, threads):
    if name == "LogReg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=2000,
                                                                  random_state=seed))
    if name == "RF":
        return RandomForestClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                                      min_samples_leaf=1, random_state=seed, n_jobs=threads)
    if name == "SVM":
        return make_pipeline(StandardScaler(), SVC(kernel="rbf", C=cfg["C"], gamma=cfg["gamma"]))
    if name == "HistGB":
        return HistGradientBoostingClassifier(max_iter=cfg["max_iter"],
                    learning_rate=cfg["learning_rate"], max_depth=cfg["max_depth"],
                    random_state=seed, early_stopping=False)
    if name == "XGB":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"],
                             learning_rate=cfg["learning_rate"], subsample=cfg["subsample"],
                             colsample_bytree=cfg["colsample_bytree"],
                             random_state=seed, n_jobs=threads, tree_method="hist")
    raise ValueError(name)


def smooth_features(x, edge_index, steps):
    """Simplified graph convolution: fixed symmetric normalized propagation."""
    src, dst = np.asarray(edge_index)
    n = x.shape[0]
    adjacency = csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)), shape=(n, n))
    adjacency.setdiag(1)
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    scale = diags(1 / np.sqrt(degree))
    operator = scale @ adjacency @ scale
    for _ in range(steps):
        x = operator @ x
    return x


class ClassicalPredictor:
    def __init__(self, classifier, features):
        self.classifier, self.features = classifier, features

    def predict(self, mask):
        return self.classifier.predict(self.features[mask])


def fit_classical(name, cfg, data, masks, seed, threads):
    source, clf_name = name.split("-", 1)
    x = data.x.cpu().numpy()
    y = data.y.cpu().numpy()
    if source == "Node2Vec":
        x = learn_embeddings(data, cfg, seed)
    elif source == "Combined":
        x = np.concatenate((x, learn_embeddings(data, cfg, seed)), axis=1)
    elif source == "SGC":
        x = smooth_features(x, data.edge_index.cpu().numpy(), cfg["steps"])
    classifier = make_classifier(clf_name, cfg, seed, threads)
    classifier.fit(x[masks[0]], y[masks[0]])
    return ClassicalPredictor(classifier, x), None


def fit_neural(name, cfg, data, masks, seed, device):
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv, SAGEConv

    set_seed(seed)
    data = data.clone().to(device)
    train, val, _ = (torch.as_tensor(m, device=device) for m in masks)
    inp, out = data.x.shape[1], int(data.y.max().item()) + 1

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            layer = {"GCN": GCNConv, "GraphSAGE": SAGEConv, "MLP": torch.nn.Linear}[name]
            self.l1 = layer(inp, cfg["hidden"])
            self.l2 = layer(cfg["hidden"], out)

        def forward(self, x, edge_index):
            x = self.l1(x) if name == "MLP" else self.l1(x, edge_index)
            x = F.dropout(F.relu(x), p=cfg["dropout"], training=self.training)
            return self.l2(x) if name == "MLP" else self.l2(x, edge_index)

    model = Model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    best_loss, best_epoch, state = float("inf"), 0, None
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        opt.zero_grad()
        logits = model(data.x, data.edge_index)
        loss = F.cross_entropy(logits[train], data.y[train])
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(data.x, data.edge_index)
            val_loss = F.cross_entropy(logits[val], data.y[val]).item()
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= cfg["patience"]:
            break
    if state is None:
        raise RuntimeError("No finite validation checkpoint.")
    model.load_state_dict(state)
    model.eval()

    class NeuralPredictor:
        def predict(self, mask):
            with torch.no_grad():
                logits = model(data.x, data.edge_index)
                return logits[torch.as_tensor(mask, device=device)].argmax(1).cpu().numpy()

    return NeuralPredictor(), best_epoch
