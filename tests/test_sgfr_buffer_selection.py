from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models.sgfr_buffer import SGFRBuffer


class SGFRBufferSelectionTest(unittest.TestCase):
    def test_global_margin_selects_highest_selection_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        labels = torch.zeros(4, dtype=torch.long)
        scores = torch.tensor([0.1, 0.9, 0.2, 0.8])

        buffer = SGFRBuffer(budget_per_class=2, strategy="global_margin")
        buffer.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
        )

        selected = buffer.buffer[0]["features"]
        self.assertEqual(selected.shape[0], 2)
        self.assertTrue(torch.equal(selected, features[[1, 3]]))

    def test_spectral_margin_accepts_selection_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        labels = torch.zeros(4, dtype=torch.long)
        scores = torch.tensor([0.1, 0.9, 0.2, 0.8])

        buffer = SGFRBuffer(
            budget_per_class=2,
            strategy="spectral_margin",
            margin_weight=1.0,
        )
        buffer.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
        )

        selected = buffer.buffer[0]["features"]
        self.assertEqual(selected.shape[0], 2)
        self.assertTrue(torch.equal(selected, features[[1, 3]]))

    def test_global_margin_requires_selection_scores(self):
        features = torch.eye(3)
        labels = torch.zeros(3, dtype=torch.long)

        buffer = SGFRBuffer(budget_per_class=2, strategy="global_margin")
        with self.assertRaisesRegex(ValueError, "requires selection_scores"):
            buffer.build_and_store(
                class_id=0,
                features=features,
                labels=labels,
                k_star=2,
            )

    def test_boundary_spectral_requires_selection_scores(self):
        features = torch.eye(3)
        labels = torch.zeros(3, dtype=torch.long)

        buffer = SGFRBuffer(budget_per_class=2, strategy="boundary_spectral")
        with self.assertRaisesRegex(ValueError, "requires selection_scores"):
            buffer.build_and_store(
                class_id=0,
                features=features,
                labels=labels,
                k_star=2,
            )

    def test_boundary_spectral_ratio_one_selects_highest_boundary_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        labels = torch.zeros(4, dtype=torch.long)
        scores = torch.tensor([0.1, 0.9, 0.2, 0.8])

        buffer = SGFRBuffer(
            budget_per_class=2,
            strategy="boundary_spectral",
            boundary_ratio=1.0,
        )
        buffer.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
        )

        selected = buffer.buffer[0]["features"]
        sources = buffer.buffer[0]["selection_source"]
        self.assertTrue(torch.equal(selected, features[[1, 3]]))
        self.assertTrue(torch.equal(sources, torch.ones(2, dtype=torch.long)))

    def test_boundary_spectral_ratio_zero_matches_spectral_sampling(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        )
        labels = torch.zeros(5, dtype=torch.long)
        scores = torch.linspace(0.0, 1.0, steps=5)

        torch.manual_seed(123)
        spectral = SGFRBuffer(budget_per_class=3, strategy="spectral_weighted")
        spectral.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
        )

        torch.manual_seed(123)
        boundary = SGFRBuffer(
            budget_per_class=3,
            strategy="boundary_spectral",
            boundary_ratio=0.0,
        )
        boundary.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
        )

        self.assertTrue(torch.equal(
            boundary.buffer[0]["features"],
            spectral.buffer[0]["features"],
        ))
        self.assertTrue(torch.equal(
            boundary.buffer[0]["selection_source"],
            torch.zeros(3, dtype=torch.long),
        ))

    def test_boundary_ratio_outside_unit_interval_fails(self):
        with self.assertRaisesRegex(ValueError, "boundary_ratio"):
            SGFRBuffer(strategy="boundary_spectral", boundary_ratio=-0.1)
        with self.assertRaisesRegex(ValueError, "boundary_ratio"):
            SGFRBuffer(strategy="boundary_spectral", boundary_ratio=1.1)

    def test_gated_boundary_ratio_one_selects_highest_boundary_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        labels = torch.zeros(4, dtype=torch.long)
        scores = torch.tensor([0.1, 0.9, 0.2, 0.8])

        buffer = SGFRBuffer(
            budget_per_class=2,
            strategy="gated_boundary_spectral",
            boundary_ratio=0.2,
        )
        buffer.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
            effective_boundary_ratio=1.0,
        )

        selected = buffer.buffer[0]["features"]
        sources = buffer.buffer[0]["selection_source"]
        self.assertTrue(torch.equal(selected, features[[1, 3]]))
        self.assertTrue(torch.equal(sources, torch.ones(2, dtype=torch.long)))

    def test_gated_boundary_ratio_zero_matches_spectral_without_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        )
        labels = torch.zeros(5, dtype=torch.long)

        torch.manual_seed(123)
        spectral = SGFRBuffer(budget_per_class=3, strategy="spectral_weighted")
        spectral.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
        )

        torch.manual_seed(123)
        gated = SGFRBuffer(
            budget_per_class=3,
            strategy="gated_boundary_spectral",
            boundary_ratio=0.2,
        )
        gated.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            effective_boundary_ratio=0.0,
        )

        self.assertTrue(torch.equal(
            gated.buffer[0]["features"],
            spectral.buffer[0]["features"],
        ))
        self.assertTrue(torch.equal(
            gated.buffer[0]["selection_source"],
            torch.zeros(3, dtype=torch.long),
        ))

    def test_gated_boundary_requires_scores_when_gate_active(self):
        features = torch.eye(3)
        labels = torch.zeros(3, dtype=torch.long)

        buffer = SGFRBuffer(budget_per_class=2, strategy="gated_boundary_spectral")
        with self.assertRaisesRegex(ValueError, "requires selection_scores"):
            buffer.build_and_store(
                class_id=0,
                features=features,
                labels=labels,
                k_star=2,
                effective_boundary_ratio=0.2,
            )

    def test_soft_gated_boundary_ratio_one_selects_highest_boundary_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        labels = torch.zeros(4, dtype=torch.long)
        scores = torch.tensor([0.1, 0.9, 0.2, 0.8])

        buffer = SGFRBuffer(
            budget_per_class=2,
            strategy="soft_gated_boundary_spectral",
            boundary_ratio=0.2,
        )
        buffer.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            selection_scores=scores,
            effective_boundary_ratio=1.0,
        )

        selected = buffer.buffer[0]["features"]
        sources = buffer.buffer[0]["selection_source"]
        self.assertTrue(torch.equal(selected, features[[1, 3]]))
        self.assertTrue(torch.equal(sources, torch.ones(2, dtype=torch.long)))

    def test_soft_gated_boundary_ratio_zero_matches_spectral_without_scores(self):
        features = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
                [1.0, 0.0, 1.0],
            ]
        )
        labels = torch.zeros(5, dtype=torch.long)

        torch.manual_seed(123)
        spectral = SGFRBuffer(budget_per_class=3, strategy="spectral_weighted")
        spectral.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
        )

        torch.manual_seed(123)
        soft = SGFRBuffer(
            budget_per_class=3,
            strategy="soft_gated_boundary_spectral",
            boundary_ratio=0.2,
        )
        soft.build_and_store(
            class_id=0,
            features=features,
            labels=labels,
            k_star=2,
            effective_boundary_ratio=0.0,
        )

        self.assertTrue(torch.equal(
            soft.buffer[0]["features"],
            spectral.buffer[0]["features"],
        ))
        self.assertTrue(torch.equal(
            soft.buffer[0]["selection_source"],
            torch.zeros(3, dtype=torch.long),
        ))

    def test_soft_gated_boundary_requires_scores_when_gate_active(self):
        features = torch.eye(3)
        labels = torch.zeros(3, dtype=torch.long)

        buffer = SGFRBuffer(
            budget_per_class=2,
            strategy="soft_gated_boundary_spectral",
        )
        with self.assertRaisesRegex(ValueError, "requires selection_scores"):
            buffer.build_and_store(
                class_id=0,
                features=features,
                labels=labels,
                k_star=2,
                effective_boundary_ratio=0.2,
            )

    def test_effective_boundary_ratio_outside_unit_interval_fails(self):
        features = torch.eye(3)
        labels = torch.zeros(3, dtype=torch.long)

        buffer = SGFRBuffer(strategy="gated_boundary_spectral")
        with self.assertRaisesRegex(ValueError, "effective_boundary_ratio"):
            buffer.build_and_store(
                class_id=0,
                features=features,
                labels=labels,
                k_star=2,
                effective_boundary_ratio=1.2,
            )


if __name__ == "__main__":
    unittest.main()
