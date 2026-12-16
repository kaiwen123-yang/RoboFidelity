"""Regression tests for evaluation denominators and paired comparisons."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import control_results as c


class Evaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old, _ = c.read_cases("historical")
        cls.new, _ = c.read_cases("shared")

    def test_failed_episode_is_not_a_zero_measurement(self):
        key = next(k for k,r in self.new.items() if r["reason"] == 1)
        a, b = self.old[key], self.new[key]
        x = c.paired([a], [b])
        self.assertEqual((x["n"], x["new_fall"], x["new_exchange_joint"]), (1, 1, 0))
        self.assertIsNone(x["new_mean_track_mae_m_s"])
        with self.assertRaises(AssertionError):
            c.score(dict(b, exchange_joint=1))

    def test_cannot_pair_different_scenarios(self):
        with self.assertRaises(AssertionError):
            c.paired([self.old["peak","now",64]], [self.new["peak","now",65]])

    def test_transfer_and_strict_counts(self):
        rows = [[d["coupled","straight",i] for i in range(64,384)] for d in (self.old,self.new)]
        x = c.paired(*rows)
        self.assertEqual((x["old_exchange_joint"],x["new_exchange_joint"]), (315,192))
        self.assertEqual(x["lost"] - x["gained"], 123)
        self.assertEqual(x["new_dense_settled"],320)
        self.assertEqual(x["new_fall"],0)

    def test_must_require_alternating_support(self):
        row = next(r for r in self.new.values() if r["exchange_joint"])
        with self.assertRaises(AssertionError):
            c.score(dict(row, post_switch_count=0))

    def test_zero_pass_rates_can_hide_very_different_fall_counts(self):
        rows = [[d["band","now",i] for i in range(64,384)] for d in (self.old,self.new)]
        x = c.paired(*rows)
        self.assertEqual((x["old_exchange_joint"],x["new_exchange_joint"]), (0,0))
        self.assertEqual((x["old_fall"],x["new_fall"]), (0,317))
