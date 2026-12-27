import unittest

import numpy as np
from sklearn.datasets import make_classification

from benchmark.data import low_label_masks, mask_hash, validate_masks
from benchmark.models import candidate_configs, make_classifier, metrics, smooth_features
from benchmark.walks import RandomWalkCorpus
from benchmark.report import holm, summarize, compare
import pandas as pd


class SplitTests(unittest.TestCase):
    def test_repeated_and_nested(self):
        y = np.repeat(np.arange(3), 60)
        low = low_label_masks(y, 11, 3, n_val=30, n_test=40)
        high = low_label_masks(y, 11, 10, n_val=30, n_test=40)
        self.assertEqual(low[0].sum(), 9)
        self.assertEqual(high[0].sum(), 30)
        self.assertTrue(np.all(low[0] <= high[0]))
        self.assertTrue(np.array_equal(low[1], high[1]))
        self.assertEqual(mask_hash(low), mask_hash(low_label_masks(y, 11, 3, 30, 40)))
        self.assertNotEqual(mask_hash(low), mask_hash(low_label_masks(y, 12, 3, 30, 40)))

    def test_overlaps_rejected(self):
        y = np.array([0, 1, 0, 1])
        with self.assertRaises(ValueError):
            validate_masks(y, [np.array([1, 1, 0, 0]), np.array([0, 1, 1, 0]),
                               np.array([0, 0, 0, 1])])


class ModelTests(unittest.TestCase):
    def test_random_walk_reproducible_and_valid(self):
        edges = np.array([[0, 1, 1, 2], [1, 0, 2, 1]])
        kwargs = dict(seed=42, walk_length=5, num_walks=2, p=0.5, q=2)
        a = list(RandomWalkCorpus(edges, 4, **kwargs))
        self.assertEqual(a, list(RandomWalkCorpus(edges, 4, **kwargs)))
        self.assertEqual(len(a), 8)
        allowed = {(str(x), str(y)) for x, y in edges.T}
        self.assertTrue(all((u, v) in allowed for walk in a for u, v in zip(walk, walk[1:])))
        self.assertEqual(a.count(["3"]), 2)

    def test_smoothing_identity_with_no_edges(self):
        x = np.eye(3, dtype=np.float32)
        np.testing.assert_allclose(smooth_features(x, np.empty((2, 0), int), 2), x)

    def test_smoothing_connected_pair(self):
        x = np.array([[2.0], [0.0]], dtype=np.float32)
        np.testing.assert_allclose(smooth_features(x, np.array([[0, 1], [1, 0]]), 1),
                                   [[1.0], [1.0]], atol=1e-6)

    def test_classifier_training_and_metrics(self):
        x, y = make_classification(n_samples=80, n_features=5, random_state=42)
        cfg = candidate_configs("Features-LogReg", "fixed", 5, 3, 2, 5, 1)[0]
        model = make_classifier("LogReg", cfg, 42, 1)
        model.fit(x[:60], y[:60])
        result = metrics(y[60:], model.predict(x[60:]), [0, 1])
        self.assertTrue(all(0 <= value <= 1 for value in result.values()))

    def test_candidates_unique(self):
        from benchmark.models import MODELS
        import json
        for model in MODELS:
            configs = candidate_configs(model, "tuned", 5, 3, 2, 5, 1)
            self.assertEqual(len(configs), 4)
            self.assertEqual(len({json.dumps(c, sort_keys=True) for c in configs}), 4)


class ReportTests(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_seed_replication_not_counted_as_split_replication(self):
        rows = []
        for model, value in (("GCN", 0.8), ("Node2Vec-RF", 0.79)):
            for seed in (42, 43):
                rows.append(dict(dataset="Cora", model=model, protocol="public", mode="fixed",
                                 labels_per_class=None, device="cpu", threads=1,
                                 mask_sha256="fixed", model_seed=seed, accuracy=value,
                                 macro_f1=value, selected_fit_seconds=1, selection_seconds=1,
                                 inference_seconds_median=.1, rss_peak_mib=100, rss_delta_mib=20))
        df = pd.DataFrame(rows)
        _, summary = summarize(df)
        self.assertTrue((summary["macro_f1_count"] == 1).all())
        res = compare(df)
        self.assertEqual(res.iloc[0].matched_runs, 2)
        self.assertEqual(res.iloc[0].matched_splits, 1)
        self.assertTrue(pd.isna(res.iloc[0].wilcoxon_p_uncorrected))


if __name__ == "__main__":
    unittest.main()
