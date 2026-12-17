"""Validate stored panel identities and counts without importing the simulator."""
import hashlib
import json
import math
from pathlib import Path
import unittest

from tools.rf_tolerance import TASKS, variants
from tools.rf_tolerance_summary import FILE, check, summarize


ROOT = Path(__file__).resolve().parents[1]


class TestTolerance(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reports = {mode: json.loads((ROOT/"data"/"rf_tolerance"/f"{mode}.json").read_bytes())
                       for mode in ("coupled", "peak")}

    def test_identities_and_pairing(self):
        weights = json.loads((ROOT/"data"/"bundles.json").read_bytes())["bundles"]["go2-inputs.zip"]["members"]
        self.assertEqual(self.reports["coupled"]["plans"], self.reports["peak"]["plans"])
        self.assertNotEqual(self.reports["coupled"]["sha256"]["inputs"], self.reports["peak"]["sha256"]["inputs"])
        for mode, r in self.reports.items():
            self.assertEqual(r["mode"], mode)
            self.assertEqual(r["sha256"]["checkpoint"], weights[f"review2/{mode}.pt"][1])
            self.assertEqual((r["checkpoint_seed"], r["checkpoint_update"]), (8011, 512))
            self.assertEqual(r["versions"]["mujoco"], "4.0.0")
            self.assertEqual(r["steps_ms"], [.2, 2, 20])
            self.assertEqual((r["steps"], r["worlds"], r["offset"]), (416, 16, 0))
            self.assertEqual(r["ids"], list(range(0, 32, 2)))
            for i, plan in enumerate(r["plans"]):
                self.assertLess(plan[4] + 30, r["steps"])
                self.assertEqual(plan[9], (1000., 0., 30.)[i % 3])
            for key, rel in (("fixture", "studies/adaptive/collect.py"), ("script", "tools/rf_tolerance.py")):
                self.assertEqual(r["sha256"][key], hashlib.sha256((ROOT/rel).read_bytes()).hexdigest())

    def test_iteration_histograms_and_repetition(self):
        for r in self.reports.values():
            n = r["worlds"] * r["steps"]
            self.assertFalse(r["warnings"])
            self.assertFalse(any(r["repeat_mismatches"].values()))
            self.assertEqual(r["statistics"]["repeat"], r["statistics"]["N8"])
            self.assertEqual(set(r["statistics"]), set(variants()) | {"mix"})
            self.assertEqual(r["tolerance_and_ls"], {k: list(v) for k, v in variants().items()})
            for k in ("N8", "N6fix", "N7fix"):
                self.assertAlmostEqual(math.prod(r["tolerance_and_ls"][k]), 1.e-10, delta=1.e-22)
            for row in r["statistics"].values():
                self.assertFalse(row["terminal"])
                self.assertEqual(sum(row["histogram"]), n * 100)
                self.assertEqual(sum(i*v for i, v in enumerate(row["histogram"])), row["newton"])
                self.assertEqual(row["at_cap"], sum(row["histogram"][100:]))

    def test_task_aggregation_and_direction(self):
        for r in self.reports.values():
            n = r["worlds"] * r["steps"]
            for c in [*r["versus_N12"].values(), *r["controls"].values()]:
                self.assertEqual(set(c["per_task"]), set(TASKS))
                self.assertEqual(sum(x["actions"] for x in c["per_task"].values()), n)
                self.assertEqual(sum(x["events"] for x in c["per_task"].values()), c["any_event"])
                self.assertEqual(sum(c["less_equal_more"]), n)
                self.assertGreaterEqual(c["any_event"], max(c[k] for k in ("swap", "locked", "support", "terminal")))
                self.assertAlmostEqual(sum(x["td_sum"] for x in c["per_task"].values())/n,
                                       c["abs_mean_p99_max"]["td"][0], places=12)
                for avg, p99, top in c["abs_mean_p99_max"].values():
                    self.assertTrue(0 <= avg <= top and 0 <= p99 <= top)
            d = r["event_direction_N6_to_N8"]
            self.assertEqual(d["stable"], n - r["versus_N12"]["N10"]["any_event"])
            self.assertLessEqual(d["mixed_improve"], d["improve"])
            self.assertLessEqual(d["mixed_harm"], d["harm"])
            if d["stable"] == n:
                err = {k: row["any_event"] for k, row in r["versus_N12"].items()}
                self.assertEqual(err["N6"] - err["N8"], d["improve"] - d["harm"])
                self.assertEqual(err["N6"] - err["mix"], d["mixed_improve"] - d["mixed_harm"])

    def test_summary_and_negative_results(self):
        report = summarize()
        self.assertEqual(report, json.loads(FILE.read_bytes()))
        self.assertEqual(len(report["receipts_sha256"]), 10)
        for m in self.reports:
            r = report["d54"][m]
            self.assertEqual(r["actions"], 64*416)
            self.assertGreater(r["statistics"]["N4"]["neval_change_pct_vs_N8"], 0)
            self.assertGreater(r["controls"]["N6_vs_N8"]["less_equal_more"][2], 0)
        coupled = report["d54"]["coupled"]
        self.assertEqual(coupled["versus_N12"]["N10"]["any_event"], 2)
        self.assertEqual(coupled["event_direction_N6_to_N8"]["harm"], 2)
        peak = report["d54"]["peak"]
        self.assertEqual(peak["statistics"]["N6"]["swaps"], peak["statistics"]["N8"]["swaps"])
        self.assertEqual(peak["controls"]["N6_vs_N8"]["swap"], 10)

    def test_broken_repeats_and_histograms_rejected(self):
        weights = json.loads((ROOT/"data"/"bundles.json").read_bytes())["bundles"]["go2-inputs.zip"]["members"]
        row = json.loads((ROOT/"data"/"rf_tolerance"/"coupled.json").read_bytes())
        row["repeat_mismatches"]["sw"] = 1
        with self.assertRaisesRegex(ValueError, "repeat failed"):
            check(row, 0, "coupled", weights)
        row["repeat_mismatches"]["sw"] = 0
        row["statistics"]["N6"]["histogram"][0] += 1
        with self.assertRaisesRegex(ValueError, "physics steps"):
            check(row, 0, "coupled", weights)


if __name__ == "__main__":
    unittest.main()
