import unittest

import torch
from torch import nn

from src.trainers.weight_alignment import apply_weight_alignment


class WeightAlignmentTests(unittest.TestCase):

    def test_scales_new_weights_to_old_mean_norm_and_keeps_bias(self):
        head = nn.Linear(2, 4)
        with torch.no_grad():
            head.weight.copy_(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.0, 1.0],
                        [2.0, 0.0],
                        [0.0, 2.0],
                    ]
                )
            )
            head.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))

        record = apply_weight_alignment(head, old_class_ids=[0, 1], new_class_ids=[2, 3])

        self.assertTrue(record["applied"])
        self.assertAlmostEqual(record["gamma"], 0.5)
        torch.testing.assert_close(
            head.weight,
            torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            ),
        )
        torch.testing.assert_close(head.bias, torch.tensor([1.0, 2.0, 3.0, 4.0]))

    def test_skips_first_task_without_old_classes(self):
        head = nn.Linear(2, 2)
        before = head.weight.detach().clone()

        record = apply_weight_alignment(head, old_class_ids=[], new_class_ids=[0, 1])

        self.assertFalse(record["applied"])
        self.assertEqual(record["reason"], "no_old_classes")
        torch.testing.assert_close(head.weight, before)

    def test_rejects_overlapping_old_and_new_class_ids(self):
        head = nn.Linear(2, 3)

        with self.assertRaises(ValueError):
            apply_weight_alignment(head, old_class_ids=[0, 1], new_class_ids=[1, 2])

    def test_rejects_unknown_class_ids(self):
        head = nn.Linear(2, 3)

        with self.assertRaises(ValueError):
            apply_weight_alignment(head, old_class_ids=[0], new_class_ids=[3])


if __name__ == "__main__":
    unittest.main()
