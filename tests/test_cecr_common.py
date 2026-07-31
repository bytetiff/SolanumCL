import unittest

import torch
import torch.nn as nn

from src.trainers.cecr_common import CeCRFeatureBuffer, cecr_loss


class TestCeCRFeatureBuffer(unittest.TestCase):
    def test_class_focused_sampler_covers_classes_without_repeats_per_cycle(self):
        buffer = CeCRFeatureBuffer(capacity=6, seed=123)
        feats = torch.arange(18, dtype=torch.float32).view(6, 3)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        buffer.add_batch(feats, labels, torch.ones(6, dtype=torch.bool))

        _sample_feats, sample_labels = buffer.sample(3)

        self.assertEqual(sorted(sample_labels.tolist()), [0, 1, 2])

    def test_buffer_preserves_per_class_quota_when_over_capacity(self):
        buffer = CeCRFeatureBuffer(capacity=4, seed=123)
        feats = torch.stack(
            [
                torch.tensor([float(label), float(idx)])
                for label in range(3)
                for idx in range(4)
            ]
        )
        labels = torch.tensor([label for label in range(3) for _idx in range(4)])
        buffer.add_batch(feats, labels, torch.ones(12, dtype=torch.bool))

        self.assertEqual(len(buffer), 4)
        self.assertEqual(set(buffer.class_ids), {0, 1, 2})
        self.assertLessEqual(max(buffer.class_counts.values()), 2)

    def test_memory_update_prefers_correct_then_closer_to_mean_samples(self):
        buffer = CeCRFeatureBuffer(capacity=2, seed=123)
        feats = torch.tensor(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [5.0, 0.0],
                [6.0, 0.0],
            ],
            dtype=torch.float32,
        )
        labels = torch.tensor([0, 0, 0, 0])
        correct = torch.tensor([True, True, False, False])
        buffer.add_batch(feats, labels, correct)

        kept = sorted(row.tolist() for row in buffer._features)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0][0], 0.0, places=6)
        self.assertAlmostEqual(kept[1][0], 0.1, places=6)


class TestCeCRLoss(unittest.TestCase):
    def test_cecr_loss_is_finite_and_backpropagates_to_head(self):
        head = nn.Linear(4, 3)
        feats = torch.randn(5, 4)
        labels = torch.tensor([0, 1, 2, 1, 0])

        logits = head(feats)
        loss = cecr_loss(
            logits,
            labels,
            [0, 1, 2],
            ce_weight=1.0,
            cecr_weight=1.0,
            temperature=1.0,
        )
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(head.weight.grad)
        self.assertTrue(torch.isfinite(head.weight.grad).all().item())


if __name__ == "__main__":
    unittest.main()
