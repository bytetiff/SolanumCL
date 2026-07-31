import math
import unittest

import torch
from torch import nn

from src.trainers.bias_correction import (
    BiCValidationBuffer,
    apply_bic_logits,
    stratified_holdout_indices,
    train_bic_correction,
)


class BiasCorrectionTests(unittest.TestCase):

    def test_apply_bic_logits_only_changes_new_class_columns(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])

        corrected = apply_bic_logits(logits, new_class_ids=[1, 3], alpha=2.0, beta=-1.0)

        self.assertTrue(torch.equal(corrected[:, [0, 2]], logits[:, [0, 2]]))
        self.assertAlmostEqual(float(corrected[0, 1]), 3.0)
        self.assertAlmostEqual(float(corrected[0, 3]), 7.0)

    def test_train_bic_correction_keeps_head_weights_frozen(self):
        head = nn.Linear(2, 3)
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [-0.5, -0.5],
                    ]
                )
            )
            head.bias.zero_()
        weight_before = head.weight.detach().clone()
        bias_before = head.bias.detach().clone()

        val_features = torch.tensor(
            [
                [2.0, 0.0],
                [1.5, 0.1],
                [0.0, 2.0],
                [0.1, 1.5],
                [-1.5, -1.5],
                [-1.2, -1.4],
            ],
            dtype=torch.float32,
        )
        val_labels = torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.long)

        record = train_bic_correction(
            head,
            val_features,
            val_labels,
            seen_class_ids=[0, 1, 2],
            new_class_ids=[2],
            epochs=3,
            lr=0.01,
            batch_size=4,
            device="cpu",
        )

        self.assertTrue(record["applied"])
        self.assertTrue(math.isfinite(record["alpha"]))
        self.assertTrue(math.isfinite(record["beta"]))
        self.assertTrue(torch.equal(head.weight.detach(), weight_before))
        self.assertTrue(torch.equal(head.bias.detach(), bias_before))

    def test_bic_validation_buffer_enforces_balanced_capacity(self):
        buffer = BiCValidationBuffer(capacity=6, seed=123)
        labels = torch.tensor([0] * 5 + [1] * 5 + [2] * 5, dtype=torch.long)
        feats = torch.arange(labels.numel() * 2, dtype=torch.float32).view(-1, 2)

        buffer.add_batch(feats, labels)

        self.assertLessEqual(len(buffer), 6)
        self.assertEqual(set(buffer.class_counts), {0, 1, 2})
        self.assertTrue(all(count <= 2 for count in buffer.class_counts.values()))

    def test_stratified_holdout_indices_are_disjoint_and_class_covered(self):
        labels = torch.tensor([0] * 10 + [1] * 10 + [2] * 10, dtype=torch.long)

        train_idx, val_idx = stratified_holdout_indices(labels, val_ratio=0.2, seed=42)

        train_set = set(train_idx.tolist())
        val_set = set(val_idx.tolist())
        self.assertFalse(train_set & val_set)
        self.assertEqual(train_set | val_set, set(range(labels.numel())))
        for cls in [0, 1, 2]:
            self.assertGreater(int((labels[val_idx] == cls).sum().item()), 0)


if __name__ == "__main__":
    unittest.main()
