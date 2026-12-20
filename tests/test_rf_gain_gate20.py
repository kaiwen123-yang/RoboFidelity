"""Checks that work with tracked evidence alone, plus the original five ZIPs when present."""
from pathlib import Path
import unittest

from tools import rf_gain_gate20 as audit

DATA = Path(__file__).resolve().parents[1]
GAIN = DATA / "local/rf-gain-20261218"
QUALITY = DATA / "local/rf-quality-20261218"
BUNDLES = (GAIN / "gain-evaluation.zip", GAIN / "gain-closed.zip",
           QUALITY / "training.zip", QUALITY / "late.zip", QUALITY / "measures.zip")


class Gate(unittest.TestCase):
    def test_out_of_order_scoring(self):
        # All fits see one sign more often. The held-out triple has the other majority.
        data = [[1., 1., 1., -1., -1., -1.], [-1., -1., -1., 1., 1., 1.]]
        self.assertEqual(len(set(audit.SPLITS)), 20)
        score, active = audit.cross_order(data)
        self.assertAlmostEqual(score, -(2 + 18 / 3) / 20)
        self.assertEqual(active, 1)
        self.assertEqual(audit.cross_order([[-1.] * 6]), (0., 0.))

    def test_single_not_sum_and_abstention(self):
        self.assertEqual(audit.decision([1., 1., .1], [3., 4., 5.]), (3., 1.))
        self.assertEqual(audit.decision([0., -1.], [5., 10.]), (0., 0.))
        self.assertEqual(audit.signed_proposal([0., 1.], [10., -4.]), (-2., .5))

    def test_population_and_pairing(self):
        report = audit.load(audit.OUTPUT)
        self.assertEqual(audit.sources(), report["sources"])
        original = audit.load(audit.GAIN / "summary.json")
        self.assertEqual(original["orders"], report["orders"])
        for axis, record in report["gain"].items():
            for kind, n in (("signed_proposal", 120), ("best_single", 120), ("frozen_lists", 120),
                            ("matched_frozen_lists", 60), ("closed_lists", 60)):
                window = record[kind]
                self.assertEqual(window["windows"], n)
                rules = window["rules"]
                for method, stats in rules.items():
                    values = stats["by_seed"]
                    self.assertEqual(len(values), 4)
                    self.assertAlmostEqual(stats["delta_D"], sum(values.values()) / 4)
                    self.assertLessEqual(stats["positive_windows"] + stats["negative_windows"], n)
                    for s in values:
                        self.assertAlmostEqual(stats["omit_seed"][s], (sum(values.values()) - values[s]) / 3)
                    self.assertLessEqual(stats["delta_D"], rules["hindsight"]["delta_D"] + 1e-12)
            for scope in ("frozen", "closed"):
                metrics = original["axes"][axis][scope]["metrics"]
                current = record[scope + "_lists"]
                self.assertAlmostEqual(current["baseline_D"], metrics["rnd0"]["mean_d"])
                for m in ("event", "td", "additive", "physics", "joint"):
                    self.assertAlmostEqual(metrics["rnd0"]["mean_d"] - metrics[m]["mean_d"],
                                           current["rules"][m]["delta_D"])
            a, b, both = record["joint_reversal"]["delta_D"]
            self.assertTrue(a > 0 and b > 0 and both < 0)

    def test_control_is_separate_from_d(self):
        report = audit.load(audit.OUTPUT)
        for steps, path in (("32", "interventions.json"), ("64", "late-summary.json")):
            old = audit.load(audit.QUALITY / path)
            for axis, result in report["continuation"][steps].items():
                methods = old["results"][axis]["methods"]
                self.assertEqual(result["strict_n"], methods["event"]["opportunities"])
                self.assertEqual(result["totals"]["event_passed"], methods["event"]["passed"])
                selected = []
                for row in result["records"]:
                    self.assertLessEqual(row["D"], row["event_D"])
                    key = str(row["seed"]) + "-" + str(row["start"])
                    selected.append(methods[row["pick"]]["by_start"][key])
                self.assertEqual(sum(selected), result["totals"]["passed"])
                self.assertAlmostEqual(result["concordance"]["rate"], old["indicators"][axis]["sampled_D"]["rate"])
        for k, v in audit.forecast().items():
            self.assertAlmostEqual(report["forecast_mae_pp"][k], v)

    @unittest.skipUnless(all(path.is_file() for path in BUNDLES), "five original archives required")
    def test_full_replay(self):
        self.assertEqual(audit.replay(GAIN, QUALITY), audit.load(audit.OUTPUT))


if __name__ == "__main__":
    unittest.main()
