import unittest
from pathlib import Path

from tools.rf_pool import read


class Overnight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        cls.data = read(cls.root/"data/review27/overnight.json")

    def test_freeze_and_unchanged_failures(self):
        for name, stats in self.data["manifests"].items():
            registered = read(self.root/f"data/review26/{name}.json")
            self.assertEqual([registered[k] for k in ("plan", "source")], [stats[k] for k in ("plan", "source")])
            self.assertEqual(registered["task_count"], sum(stats["states"].values()))
        self.assertEqual(self.data["manifests"]["relay26"]["states"], dict(done=39, failed=6, blocked=29))
        self.assertEqual(len(self.data["original_replay"]), 8)

    def test_go2_coverage_and_quality(self):
        long = self.data["long"]
        self.assertIsNone(long["coarser_04"]["matched_t7"])
        self.assertEqual(sum(map(len, long["coarser_04"]["both_confirmed"])), 6)
        for k, r in long["arms"].items():
            self.assertEqual(len(r["per_seed"]), 24)
            self.assertEqual(sum(r["excluding"].values()), 23040)
            self.assertEqual(r["excluding"]["success"], r["strict"])
            self.assertEqual(sum(x[1] for x in r["per_seed"].values()), r["fall"])
            self.assertEqual(r["snapshots"], 192)
            if k.endswith("-2"):
                self.assertEqual(r["audit_panels"], 576)
                self.assertEqual(r["first_change"], {})
                self.assertEqual(len(r["confirmations"]), 7)
        d = long["exact_02"]
        self.assertAlmostEqual(d["saving"], 1-d["new"]/d["old"])
        self.assertAlmostEqual(d["saving"], .26833878, places=7)
        self.assertLess(long["coarser_04"]["strict_pp"]["estimate"], -2)

    def test_hand_and_paired_units(self):
        compare = self.data["spin"]["arms"]
        for b, n in ((1, 0), (2, 3)):
            for mode in ("shared", "independent", "dynamic"):
                row = compare[f"train-{b}-{mode}"]
                self.assertEqual(row["n"], n)
                self.assertIsNone(row["t4"])
                self.assertEqual(len(row["scores"]), 6)
                self.assertEqual(sum(len(x) for x in row["scores"].values()), 30)
        for branch in ("tenure", "exchange"):
            for key, row in self.data[branch]["screens"].items():
                self.assertEqual(sum(row["strict_by_order"]), row["strict"])
                if key != "high":
                    self.assertEqual(row["strict_vs_random_pp"]["identities"], 24)
