import unittest

import torch

from src.evaluators.ranpac import RanPACClassifier


class TestRanPACClassifier(unittest.TestCase):
    def test_update_predict_and_evaluate_are_finite(self):
        clf = RanPACClassifier(
            input_dim=2,
            class_count_total=2,
            projection_dim=16,
            seed=7,
            ridge=1.0,
        )
        features = torch.tensor(
            [[-2.0, 0.0], [-1.5, 0.2], [1.5, 0.0], [2.0, -0.2]],
            dtype=torch.float32,
        )
        labels = torch.tensor([0, 0, 1, 1])

        clf.update(features, labels)
        preds = clf.predict(features)
        acc = clf.evaluate(features, labels)

        self.assertEqual(preds.shape, labels.shape)
        self.assertGreaterEqual(acc, 50.0)
        self.assertTrue(torch.isfinite(clf.weights).all().item())

    def test_allowed_class_ids_restricts_prediction_scope(self):
        clf = RanPACClassifier(
            input_dim=2,
            class_count_total=2,
            projection_dim=0,
            seed=7,
            ridge=1.0,
            activation="none",
        )
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
        labels = torch.tensor([0, 1])

        clf.update(features, labels)
        preds = clf.predict(features, allowed_class_ids=[1])

        self.assertEqual(preds.tolist(), [1, 1])

    def test_auto_ridge_selects_positive_candidate(self):
        clf = RanPACClassifier(
            input_dim=3,
            class_count_total=3,
            projection_dim=8,
            seed=3,
            ridge_mode="auto",
        )
        features = torch.randn(12, 3)
        labels = torch.tensor([0, 1, 2] * 4)

        clf.update(features, labels)

        self.assertGreater(clf.current_ridge, 0.0)


if __name__ == "__main__":
    unittest.main()
