"""Check the completed study at its prespecified denominators."""
import json
from pathlib import Path
import unittest

from tools import rf_six_report as r
from tools import rf_six_receipts as audit


class CompletedWaves(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report,cls.table=r.summarize()

    def test_complete_ledger(self):
        self.assertEqual(r.load(r.BASE/"finished.json")["failed"],[])
        self.assertEqual(len(self.table),6*8*8)
        self.assertEqual(len(list((r.BASE/"evaluation").glob("*.time"))),48)
        self.assertEqual(len(list((r.BASE/"evaluation").glob("*.json"))),48)
        r.output(r.BASE,self.report,self.table,False)

    def test_original_decision_rule(self):
        self.assertEqual(sum(v["confirmed"] for v in self.report["groups"].values()),1)
        self.assertEqual(self.report["groups"]["learning"]["hits"][8444],[448,512])
        self.assertEqual([self.report["groups"][k]["final_qualified"] for k in r.ARMS],[4,0,2,1,2,2])
        self.assertEqual(self.report["learning_minus_reference"]["high"]["won"],3)
        self.assertEqual(self.report["learning_minus_reference"]["event"]["won"],5)

    def test_failure_partition(self):
        for arm,g in self.report["groups"].items():
            a=audit.failures(r.BASE,arm)
            self.assertEqual(a["pass"],g["stops"])
            self.assertEqual(sum(a.values()),7680)
            self.assertLessEqual(a["full"],sum(g["safety"][k] for k in ("fall","joint_limit","nonfinite")))
        self.assertEqual(audit.failures(r.BASE,"learning")["before"],1139)

    def test_same_starts_and_denominators(self):
        for arm in r.ARMS:
            run=r.train(r.BASE,arm)
            for step in (64,128,320):
                if arm!="learning":
                    continue
                partial=r.load(r.BASE/f"progress/learning-{step}.json")
                for seed,learner in partial["learners"].items():
                    self.assertEqual(learner["checkpoints"][str(step)],
                                     run["learners"][seed]["checkpoints"][str(step)])
            for step in r.STEPS:
                detail=r.load(r.BASE/f"evaluation/{arm}-{step}.json")
                self.assertEqual(detail["locked_crosscheck"],[0,9,18] if step==512 else [])
                self.assertEqual(detail["torch"],run["torch"])
                self.assertEqual(detail["gpu"],run["device"])
                self.assertEqual(detail["mjwarp"],run["mjwarp"])
