"""Check that reference changes cannot silently change the cohort or cost denominator."""
import json
import unittest
from tools import rf_review22 as review


class ReferenceReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot=json.loads((review.DATA/"counts.json").read_bytes())
        cls.report=review.calculate(cls.snapshot)

    def test_replay(self):
        self.assertEqual(self.report,json.loads((review.DATA/"review.json").read_bytes()))
        self.assertEqual(self.report["historical"]["confirmed_by_point"][-2:],[60,112])
        self.assertEqual(self.report["current"]["confirmed_by_point"][-2:],[64,117])

    def test_denominator(self):
        row=self.report["c01_c02"]
        hi=row["arms"]["high"]
        lo=row["arms"]["low"]
        self.assertEqual([hi["qualified"],lo["qualified"]],[6,4])
        self.assertEqual(hi["policies"],lo["policies"])
        self.assertEqual(hi["final_single"],lo["final_single"])
        self.assertLess(lo["train_per_qualified"],hi["train_per_qualified"])
        self.assertGreater(lo["all_per_qualified"],hi["all_per_qualified"])
        old=row["paired"]["score"]
        alt=self.report["same_coarse_arm_extra_references"]["score"]
        self.assertEqual((old["treatment"],old["seeds"]),(alt["treatment"],alt["seeds"]))

    def test_seed_weights(self):
        groups=self.report["families"]
        a,b,all_seeds=[groups[k]["score"] for k in ("first_two_53","third_12","historical_65")]
        self.assertEqual(a["seeds"]+b["seeds"],all_seeds["seeds"])
        expected=sum(x["paired_pp"]["mean"]*x["seeds"] for x in (a,b))/all_seeds["seeds"]
        self.assertAlmostEqual(expected,all_seeds["paired_pp"]["mean"])
