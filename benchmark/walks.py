from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix


class RandomWalkCorpus:
    """Repeatable second-order Node2Vec walks; iterable to avoid storing the corpus."""

    def __init__(self, edge_index, num_nodes, *, seed, walk_length, num_walks, p=1.0, q=1.0):
        if min(p, q) <= 0 or min(walk_length, num_walks) < 1:
            raise ValueError("p, q, walk length and count must be positive.")
        src, dst = np.asarray(edge_index)
        matrix = csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)),
                            shape=(num_nodes, num_nodes))
        matrix = matrix.maximum(matrix.T)
        matrix.setdiag(0)
        matrix.eliminate_zeros()
        matrix.sort_indices()
        self.neighbors = [matrix.indices[matrix.indptr[i]:matrix.indptr[i+1]]
                          for i in range(num_nodes)]
        self.neighbor_sets = [set(row.tolist()) for row in self.neighbors]
        self.num_nodes = num_nodes
        self.seed, self.walk_length, self.num_walks = seed, walk_length, num_walks
        self.p, self.q = p, q

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        for _ in range(self.num_walks):
            for start in rng.permutation(self.num_nodes):
                path = [int(start)]
                while len(path) < self.walk_length:
                    neighbors = self.neighbors[path[-1]]
                    if not len(neighbors):
                        break
                    if len(path) == 1 or (self.p == 1 and self.q == 1):
                        nxt = neighbors[rng.integers(len(neighbors))]
                    else:
                        previous = path[-2]
                        prev_neighbors = self.neighbor_sets[previous]
                        weights = np.array([1/self.p if n == previous else
                                            1.0 if n in prev_neighbors else 1/self.q
                                            for n in neighbors], dtype=float)
                        nxt = rng.choice(neighbors, p=weights / weights.sum())
                    path.append(int(nxt))
                yield [str(n) for n in path]


def stable_hash(text):
    import zlib
    return zlib.crc32(text.encode("utf-8"))


def learn_embeddings(data, cfg, seed):
    from gensim.models import Word2Vec

    corpus = RandomWalkCorpus(data.edge_index.cpu().numpy(), data.num_nodes,
                              seed=seed, walk_length=cfg["walk_length"],
                              num_walks=cfg["num_walks"], p=cfg["p"], q=cfg["q"])
    model = Word2Vec(sentences=corpus, vector_size=cfg["dimension"],
                     window=cfg["window"], min_count=1, sg=1,
                     workers=1, epochs=cfg["embedding_epochs"],
                     seed=seed, hashfxn=stable_hash, batch_words=128)
    # Isolates can have no context; explicitly zero rather than assign random vectors.
    return np.stack([model.wv[str(i)] if len(corpus.neighbors[i])
                     else np.zeros(cfg["dimension"], dtype=np.float32)
                     for i in range(data.num_nodes)]).astype(np.float32)
