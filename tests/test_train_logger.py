from io import StringIO
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.train_logger import TrainLogger


class TrainLoggerTest(unittest.TestCase):
    def test_quiet_level_suppresses_normal_events(self):
        stream = StringIO()
        logger = TrainLogger("quiet", stream=stream)

        logger.run_start(1, 5, 42, {"dataset": "cifar100"})
        logger.task_start(1, 10, "task_00", classes=range(10), total_classes=10)
        logger.row("eval", ["R[0,0]=90.00%"])

        self.assertEqual(stream.getvalue(), "")

    def test_normal_level_formats_key_events(self):
        stream = StringIO()
        logger = TrainLogger("normal", stream=stream, flush_status=False)

        logger.run_start(3, 5, 56, {"dataset": "cifar100", "method": "sgfr"})
        logger.task_start(7, 10, "task_06", classes=range(60, 70), total_classes=70)
        logger.row("eval", ["R[6,6]=55.42%", "margin=-0.18", "pos=55.42%"])
        logger.run_done(264.0, {"avg_acc": "69.26%", "bwt": "+12.81%"})

        output = stream.getvalue()
        self.assertIn("Run 3/5  seed=56", output)
        self.assertIn("config: dataset=cifar100 | method=sgfr", output)
        self.assertIn("Task 07/10  task_06  classes=60..69  total=70", output)
        self.assertIn("eval        R[6,6]=55.42%  margin=-0.18  pos=55.42%", output)
        self.assertIn("Run done in 4.4 min", output)
        self.assertIn("metrics     avg_acc=69.26%  bwt=+12.81%", output)

    def test_debug_rows_are_gated_by_level(self):
        normal_stream = StringIO()
        TrainLogger("normal", stream=normal_stream).debug("diag", ["hidden"])
        self.assertEqual(normal_stream.getvalue(), "")

        debug_stream = StringIO()
        TrainLogger("debug", stream=debug_stream).debug("diag", ["shown"])
        self.assertIn("diag        shown", debug_stream.getvalue())

    def test_format_duration_is_stable(self):
        self.assertEqual(TrainLogger.format_duration(5.0), "5.0s")
        self.assertEqual(TrainLogger.format_duration(90.0), "1.5 min")

    def test_unknown_log_level_fails_fast(self):
        with self.assertRaisesRegex(ValueError, "unknown log level"):
            TrainLogger("chatty")


if __name__ == "__main__":
    unittest.main()
