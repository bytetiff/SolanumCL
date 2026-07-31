import unittest

from src.trainers.derpp_head_alignment import _adaptive_head_alignment_steps


class AdaptiveHeadAlignmentStepsTest(unittest.TestCase):
    def test_gap_below_low_disables_alignment(self):
        steps, scale = _adaptive_head_alignment_steps(5.0, 10.0, 35.0, 100)

        self.assertEqual(steps, 0)
        self.assertEqual(scale, 0.0)

    def test_gap_above_high_uses_max_steps(self):
        steps, scale = _adaptive_head_alignment_steps(50.0, 10.0, 35.0, 100)

        self.assertEqual(steps, 100)
        self.assertEqual(scale, 1.0)

    def test_mid_gap_uses_ceiled_scaled_steps(self):
        steps, scale = _adaptive_head_alignment_steps(22.5, 10.0, 35.0, 101)

        self.assertEqual(steps, 51)
        self.assertAlmostEqual(scale, 0.5)

    def test_invalid_gap_range_raises(self):
        with self.assertRaises(ValueError):
            _adaptive_head_alignment_steps(20.0, 35.0, 10.0, 100)


if __name__ == "__main__":
    unittest.main()
