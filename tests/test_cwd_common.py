import unittest

import torch
import torch.nn as nn

from src.trainers.cwd_common import (
    CwDFeatureBuffer,
    cwd_consistency_loss,
    cwd_weight_alignment_loss,
    train_task_cwd,
)


class _Head(nn.Module):
    def __init__(self, in_dim: int, n_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_dim, n_classes)
        self.n_classes = n_classes

    def forward(self, x):
        return self.fc(x)


class TestCwDFeatureBuffer(unittest.TestCase):
    def test_sample_returns_teacher_logits_and_mask(self):
        buffer = CwDFeatureBuffer(capacity=6, seed=123)
        feats = torch.arange(18, dtype=torch.float32).view(6, 3)
        labels = torch.tensor([0, 0, 1, 1, 2, 2])
        teacher_logits = torch.randn(6, 3)
        buffer.add_batch(feats, labels, teacher_logits)

        sample = buffer.sample(4)

        self.assertIsNotNone(sample)
        sample_feats, sample_labels, teachers, teacher_mask = sample
        self.assertEqual(sample_feats.shape, (4, 3))
        self.assertEqual(sample_labels.shape, (4,))
        self.assertEqual(teachers.shape, (4, 3))
        self.assertTrue(teacher_mask.all().item())

    def test_buffer_preserves_per_class_quota_when_over_capacity(self):
        buffer = CwDFeatureBuffer(capacity=4, seed=123)
        feats = torch.stack(
            [
                torch.tensor([float(label), float(idx)])
                for label in range(3)
                for idx in range(4)
            ]
        )
        labels = torch.tensor([label for label in range(3) for _idx in range(4)])
        teacher_logits = torch.randn(12, 3)
        buffer.add_batch(feats, labels, teacher_logits)

        self.assertEqual(len(buffer), 4)
        self.assertEqual(set(buffer.class_ids), {0, 1, 2})
        self.assertLessEqual(max(buffer.class_counts.values()), 2)

    def test_memory_update_keeps_closer_to_running_class_mean_samples(self):
        buffer = CwDFeatureBuffer(capacity=2, seed=123)
        feats = torch.tensor(
            [
                [0.0, 0.0],
                [0.1, 0.0],
                [0.2, 0.0],
                [10.0, 0.0],
            ],
            dtype=torch.float32,
        )
        labels = torch.tensor([0, 0, 0, 0])
        teacher_logits = torch.randn(4, 1)
        buffer.add_batch(feats, labels, teacher_logits)

        kept = sorted(row.tolist() for row in buffer._features)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0][0], 0.1, places=6)
        self.assertAlmostEqual(kept[1][0], 0.2, places=6)


class TestCwDLosses(unittest.TestCase):
    def test_consistency_loss_is_finite_and_backpropagates(self):
        logits = torch.randn(5, 4, requires_grad=True)
        teachers = torch.randn(5, 3)
        mask = torch.ones(5, 3, dtype=torch.bool)

        loss = cwd_consistency_loss(logits, teachers, mask, temperature=2.0)
        loss.backward()

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all().item())

    def test_weight_alignment_loss_is_zero_on_first_task(self):
        head = _Head(4, 3)

        loss = cwd_weight_alignment_loss(head, [0, 1, 2])

        self.assertEqual(float(loss.item()), 0.0)

    def test_weight_alignment_loss_penalizes_old_new_norm_mismatch(self):
        head = _Head(2, 3)
        with torch.no_grad():
            head.fc.weight.copy_(
                torch.tensor(
                    [
                        [3.0, 0.0],
                        [3.0, 0.0],
                        [0.1, 0.0],
                    ]
                )
            )

        loss = cwd_weight_alignment_loss(head, [2])

        self.assertGreater(float(loss.item()), 0.0)

    def test_train_task_cwd_updates_head_with_replay_teacher_logits(self):
        head = _Head(4, 3)
        buffer = CwDFeatureBuffer(capacity=6, seed=123)
        replay_feats = torch.randn(6, 4)
        replay_labels = torch.tensor([0, 0, 1, 1, 2, 2])
        replay_teachers = torch.randn(6, 3)
        buffer.add_batch(replay_feats, replay_labels, replay_teachers)
        feats = torch.randn(8, 4)
        labels = torch.tensor([0, 1, 2, 0, 1, 2, 1, 0])
        before = head.fc.weight.detach().clone()

        train_task_cwd(
            head=head,
            buffer=buffer,
            feats=feats,
            labels=labels,
            seen_class_ids=[0, 1, 2],
            current_class_ids=[0, 1, 2],
            n_epochs=1,
            batch_size=4,
            lr=1e-2,
            ce_weight=1.0,
            consistency_weight=1.0,
            war_weight=0.1,
            temperature=2.0,
            replay_ratio=1.0,
            device="cpu",
        )

        self.assertFalse(torch.equal(before, head.fc.weight.detach()))


if __name__ == "__main__":
    unittest.main()
