"""Reconcile stored CPU gait diagnostics without loading a simulation stack."""
import json
import unittest

from tools.rf_contact15 import FILE, r, summarize


class TestContacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads(FILE.read_bytes())

    def test_identities_and_horizons(self):
        self.assertEqual(len(self.data["panels"]), 8)
        for row in self.data["panels"].values():
            old = json.loads((r.FILE if row["command"] == 8015 else r.FRESH).read_bytes())
            rule = "det" if row["noise"] is None else "sample_front"
            ref, = [x for x in old["results"] if x["name"] == "fixed-8015" and x["rule"] == "det"]
            actual, = [x for x in old["results"] if (x["name"], x["rule"], x["seed"]) ==
                       ("fixed-8015", rule, row["noise"])]
            self.assertEqual(actual["trace"], row["source_trace"])
            self.assertEqual([v["id"] for v in row["rows"]], list(range(32)))
            for i, v in enumerate(row["rows"]):
                self.assertEqual(v["paired_fall"], bool(ref["bits"][i] & 3))
                self.assertEqual(v["actual_fall"], bool(actual["bits"][i] & 3))
                self.assertEqual(v["end_ms"], 20*min(600, ref["first"][i]+1))

    def test_time_partition(self):
        for p in self.data["panels"].values():
            for v in p["rows"]:
                for h, length in (("first_s", 1000), ("second_s", 1000), ("before_endpoint", 500)):
                    part = v[h]
                    self.assertEqual(sum(part[k] for k in ("front_only_ms", "rear_only_ms", "one_ms",
                                     "diagonal_ms", "none_ms", "three_plus_ms", "side_ms")), length)
                    self.assertTrue(all(0 <= n <= length for n in part["stance_ms"]))
                    self.assertLessEqual(sum(n for _, n in part["runs"]), length)
                    self.assertTrue(all(0 <= state < 16 and n >= 10 and not n % 2 for state, n in part["runs"]))

    def test_threshold_counterexamples(self):
        checks = summarize(self.data)
        self.assertEqual(checks["det_shorter_diagonal"]["first_s"], 179)
        self.assertEqual(checks["det_shorter_diagonal"]["second_s"], 180)
        self.assertEqual(checks["det_fall"]["aligned"]["front_only_20"]["before"], [54, 60, 60])
        self.assertEqual(checks["det_fall"]["aligned"]["front_only_100"]["before"], [0, 23, 60])
        self.assertEqual(checks["det_completed"]["aligned"]["front_only_20"]["count"], 2)
        self.assertEqual(checks["matched"]["aligned"]["front_only_20"]["count"], 5)
        self.assertEqual(checks["matched"]["retained"]["front_only_20"]["count"], 10)
