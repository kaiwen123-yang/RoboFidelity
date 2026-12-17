"""Offline checks for the 32-Adam-step counterfactual. No tensor library required."""
import unittest

from tools import rf_ppo32_summary as s


class TestPPO32(unittest.TestCase):
    def test_comparison(self):
        self.assertEqual(s.compare([1., 2., 1.], [2., 1., 1.]), dict(wins=1, losses=1, ties=1))
        self.assertEqual(s.rank(.00001, 0), 0)
        self.assertEqual(s.rank(.0002, 0), -1)
        self.assertEqual(s.agreement([1., 2., 3.], [2., 1., 3.], [2., 2., 1.], [1., 1., 5.]),
                         dict(same=1, reversed=1, any_tie=1))
        self.assertEqual(s.location(38), [64, 12])

    def test_balanced_calibration(self):
        a = [[1., -1.] + [0.]*14 for _ in range(416)]
        s.calibration(a)
        a[50][2] += .1
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            s.calibration(a)
        a[50][2] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            s.calibration(a)

    def test_tampered_receipts(self):
        p = s.old.FOLDER/"coupled-N6.json"
        calibration = s.digest(s.DIR/"coupled-N6-calibration.json")
        src = s.DIR/"coupled-N6-32.json"
        args = (s.read(p), "32", calibration, s.digest(p))
        row = s.read(src)
        row["runs"][2]["start"] += 1
        with self.assertRaisesRegex(ValueError, "reordered"):
            s.validate(row, *args)
        row = s.read(src)
        row["runs"][0]["N10"]["relative_pct"]["N12"] += .05
        with self.assertRaisesRegex(ValueError, "asymmetric"):
            s.validate(row, *args)
        row = s.read(src)
        row["runs"][0]["N10"]["relative_pct"]["td"] += 1000.
        with self.assertRaisesRegex(ValueError, "triangle"):
            s.validate(row, *args)
        row["calibration"] = "wrong"
        with self.assertRaisesRegex(ValueError, "changed"):
            s.validate(row, *args)

    def test_stored_aggregates(self):
        report = s.build()
        self.assertEqual(report, s.read(s.SUMMARY))
        self.assertEqual(len(report["files"]), 16)
        self.assertEqual(len(report["comparisons"]), 4)
        for panel, out in report["comparisons"].items():
            for ref in s.old.REFS:
                self.assertEqual(out[ref]["methods"][ref]["ppo32"]["worst"], 0)
                for contrast in out[ref]["contrasts"].values():
                    for vals in [contrast["virtual"], contrast["ppo32"], *contrast["per_order"],
                                 contrast["order_agreement"], contrast["virtual_agreement"]]:
                        self.assertEqual(sum(vals.values()), 39)
                for row in out[ref]["methods"].values():
                    self.assertLessEqual(row["ppo32"]["median"], row["ppo32"]["worst"])
            for agreement in out["reference_agreement"].values():
                self.assertEqual(sum(agreement.values()), 39)
            previous = s.read(s.old.PATH)["comparisons"][panel]["N12"]["methods"]["td"]
            observed = out["N12"]["contrasts"]["signed_vs_td"]["virtual"]
            self.assertEqual((observed["wins"], observed["losses"]),
                             (previous["wins_signed"], previous["losses_signed"]))
