"""Integrity checks for the no-training crossover, using individual receipts."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"tools"))
import restart_results as rr


class Restart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.left = json.loads((rr.BASE / "records/stock-fixed-1.json").read_bytes())
        cls.right = json.loads((rr.BASE / "records/fixed-fixed-1.json").read_bytes())

    def test_wrong_model(self):
        changed = dict(self.left, actor=self.right["actor"])
        with self.assertRaises(AssertionError):
            rr.validate(changed, "stock", "fixed", 1)

    def test_wrong_schedule(self):
        with self.assertRaises(AssertionError):
            rr.validate(dict(self.left, matrix="wrong"), "stock", "fixed", 1)

    def test_lost_gained_are_not_net(self):
        fwd = rr.contrast(self.left, self.right)
        rev = rr.contrast(self.right, self.left)
        self.assertEqual(fwd["lost"], rev["gained"])
        self.assertEqual(fwd["gained"], rev["lost"])
        self.assertEqual(fwd["flipped"], len(fwd["lost"]) + len(fwd["gained"]))
        self.assertGreater(fwd["flipped"], abs(fwd["net"]))

    def test_single_label_flip(self):
        changed = copy.deepcopy(self.left)
        a = changed["cases"]["exchange_joint"]
        a[0] = not a[0]
        with self.assertRaises(AssertionError):
            rr.validate(changed, "stock", "fixed", 1)

    def test_wrong_case_order(self):
        changed = copy.deepcopy(self.left)
        changed["cases"]["world"].reverse()
        with self.assertRaises(AssertionError):
            rr.validate(changed, "stock", "fixed", 1)

    def test_changed_denominator(self):
        changed = copy.deepcopy(self.left)
        changed["stops"]["n"] = 384
        with self.assertRaises(AssertionError):
            rr.validate(changed, "stock", "fixed", 1)
