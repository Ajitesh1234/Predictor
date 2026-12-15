"""Tests for research/sabotage_drill.py. Made-up prices; no network, no orders."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "research")]
import sabotage_drill as sd  # noqa: E402


class DrillTest(unittest.TestCase):
    def test_clean_data_is_traded(self):
        out = sd.run("no fault")
        self.assertEqual(out[:4], ("traded", 99, 10, 10))

    def test_the_existing_missing_data_guard_is_seen(self):
        self.assertEqual(sd.run("30 stocks missing")[0], "stopped")

    def test_judging(self):
        self.assertFalse(sd.judge("stop", ("traded", 3, 1, 1, True, 0.0)))
        self.assertFalse(sd.judge("leave S000 out", ("traded", 99, 10, 10, True, 0.0)))
        self.assertTrue(sd.judge("leave S000 out", ("traded", 98, 10, 10, False, 0.0)))


if __name__ == "__main__":
    unittest.main()
