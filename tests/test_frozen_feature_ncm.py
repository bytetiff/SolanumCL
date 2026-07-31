import unittest

import torch

from src.evaluators.frozen_feature_ncm import (
    compute_ncm_prototypes,
    evaluate_ncm_features,
    predict_ncm,
    summarize_r_matrix,
)


class FrozenFeatureNCMTest(unittest.TestCase):
    def test_cosine_ncm_predicts_nearest_prototype(self):
        features = torch.tensor(
            [
                [1.0, 0.0],
                [0.8, 0.2],
                [0.0, 1.0],
                [0.2, 0.8],
            ]
        )
        labels = torch.tensor([0, 0, 1, 1])
        prototypes = compute_ncm_prototypes(features, labels, [0, 1], metric="cosine")

        query = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        preds = predict_ncm(query, prototypes, metric="cosine")

        self.assertEqual(preds.tolist(), [0, 1])

    def test_allowed_class_ids_mask_predictions(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        prototypes = compute_ncm_prototypes(features, labels, [0, 1], metric="euclidean")

        preds = predict_ncm(
            torch.tensor([[0.0, 1.0]]),
            prototypes,
            metric="euclidean",
            allowed_class_ids=[0],
        )

        self.assertEqual(preds.tolist(), [0])

    def test_evaluate_ncm_features_returns_percent_accuracy(self):
        features = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        prototypes = compute_ncm_prototypes(features, labels, [0, 1])

        acc = evaluate_ncm_features(features, labels, prototypes)

        self.assertEqual(acc, 100.0)

    def test_summarize_r_matrix(self):
        summary = summarize_r_matrix(
            [
                [50.0, 40.0, 45.0],
                [None, 60.0, 55.0],
                [None, None, 70.0],
            ]
        )

        self.assertAlmostEqual(summary["avg_acc"], 56.66667)
        self.assertAlmostEqual(summary["bwt"], -5.0)
        self.assertAlmostEqual(summary["avg_forgetting"], 5.0)


if __name__ == "__main__":
    unittest.main()
