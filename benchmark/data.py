from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


PLANETOID = ("Cora", "CiteSeer", "PubMed")
HETEROPHILOUS = ("Roman-empire", "Amazon-ratings")
DATASETS = PLANETOID + HETEROPHILOUS


def load_dataset(name: str, root: Path):
    from torch_geometric.datasets import HeterophilousGraphDataset, Planetoid
    from torch_geometric.utils import to_undirected

    if name in PLANETOID:
        dataset = Planetoid(root=str(root / name), name=name, split="public")
    elif name in HETEROPHILOUS:
        dataset = HeterophilousGraphDataset(root=str(root / name), name=name)
    else:
        raise ValueError(f"Unknown dataset: {name}")
    data = dataset[0]
    data.x = data.x.float()
    data.y = data.y.long().view(-1)
    if name == "CiteSeer":
        # PyG pads absent test IDs with all-zero one-hot rows before argmax;
        # these 15 missing labels otherwise become artificial class-zero labels.
        # Recover label eligibility from the official raw index and label files.
        import pickle
        raw = Path(dataset.raw_dir)
        with (raw / "ind.citeseer.ally").open("rb") as f:
            ally = pickle.load(f, encoding="latin1")
        test_ids = np.loadtxt(raw / "ind.citeseer.test.index", dtype=np.int64)
        missing = np.setdiff1d(np.arange(len(ally), data.num_nodes), test_ids)
        data.y[missing] = -1
    data.edge_index = to_undirected(data.edge_index, num_nodes=data.num_nodes)
    return data


def validate_masks(y, masks):
    y = np.asarray(y)
    masks = tuple(np.asarray(m, dtype=bool) for m in masks)
    if any(m.shape != y.shape or not m.any() for m in masks):
        raise ValueError("Each mask must be nonempty and match labels.")
    if np.sum(np.stack(masks), axis=0).max() > 1:
        raise ValueError("Train, validation and test overlap.")
    if not np.array_equal(np.unique(y[masks[0]]), np.unique(y[y >= 0])):
        raise ValueError("Training must contain all classes.")
    if any((y[m] < 0).any() for m in masks):
        raise ValueError("Masks contain unlabeled nodes.")
    return masks


def low_label_masks(y, split_seed, labels_per_class, n_val=500, n_test=1000):
    """Fixed held-out nodes across label budgets; nested training subsets."""
    y = np.asarray(y)
    rng = np.random.default_rng(split_seed)
    classes = np.unique(y[y >= 0])
    eligible = np.flatnonzero(y >= 0)
    # Reserve the maximum common held-out partition first. This seed defines
    # the same validation/test nodes for every label budget.
    held_out = rng.permutation(eligible)
    val_ids, test_ids = held_out[:n_val], held_out[n_val:n_val+n_test]
    pool = held_out[n_val+n_test:]
    if len(test_ids) != n_test or len(val_ids) != n_val:
        raise ValueError("Not enough labeled nodes for requested hold-outs.")
    train_ids = []
    for label in classes:
        ids = pool[y[pool] == label]
        if len(ids) < labels_per_class:
            raise ValueError(f"Class {label} has only {len(ids)} eligible training nodes.")
        train_ids.extend(ids[:labels_per_class])
    masks = []
    for ids in (train_ids, val_ids, test_ids):
        mask = np.zeros(y.size, dtype=bool)
        mask[ids] = True
        masks.append(mask)
    return validate_masks(y, masks)


def get_masks(data, dataset, protocol, split_seed, labels_per_class):
    y = data.y.cpu().numpy()
    if protocol == "public":
        if dataset not in PLANETOID:
            raise ValueError("Public Planetoid split only supports citation datasets.")
        masks = [getattr(data, f"{part}_mask").cpu().numpy() for part in ("train", "val", "test")]
    elif protocol == "official":
        if dataset not in HETEROPHILOUS:
            raise ValueError("Official multi-splits only support heterophilous datasets.")
        masks = [getattr(data, f"{part}_mask")[:, split_seed].cpu().numpy()
                 for part in ("train", "val", "test")]
    elif protocol == "low-label":
        masks = low_label_masks(y, split_seed, labels_per_class)
    else:
        raise ValueError(protocol)
    return validate_masks(y, masks)


def mask_hash(masks):
    return hashlib.sha256(np.stack(masks).astype(np.uint8).tobytes()).hexdigest()


def graph_statistics(data):
    y = data.y.cpu().numpy()
    edges = data.edge_index.cpu().numpy()
    src, dst = edges
    valid = (y[src] >= 0) & (y[dst] >= 0) & (src != dst)
    degree = np.bincount(src[src != dst], minlength=len(y))
    return {
        "nodes": int(len(y)),
        "labeled_nodes": int(np.sum(y >= 0)),
        "directed_edge_entries": int(edges.shape[1]),
        "undirected_nonloop_edges": int(np.count_nonzero(src < dst)),
        "self_loops": int(np.count_nonzero(src == dst)),
        "features": int(data.x.shape[1]),
        "classes": int(len(np.unique(y[y >= 0]))),
        "isolated_nodes": int(np.count_nonzero(degree == 0)),
        "degree_mean": float(degree.mean()),
        "degree_median": float(np.median(degree)),
        "edge_homophily": float(np.mean(y[src[valid]] == y[dst[valid]])) if valid.any() else None,
    }
