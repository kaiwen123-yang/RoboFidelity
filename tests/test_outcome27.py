import copy
import unittest
from unittest.mock import patch

from tools import rf_outcome27 as o


class Outcome(unittest.TestCase):
    def test_job_coverage(self):
        self.assertEqual(set(o.NAMES),{p.stem for p in (o.ROOT/"data/review27").glob("*27.json")
                                      if "task_count" in o.read(p) and p.stem in o.NAMES})
        self.assertEqual(len(o.ANALYSES),len(o.NAMES))
        self.assertEqual(list(o.ANALYSES)[-1],"delivery")
        self.assertEqual(o.NAMES[-1],"single27")

    def test_do_not_substitute_throughput_or_change_count(self):
        a = dict(available=True, work=201326592, reproducible=True, target=6, t6=500, train_s=200, n=7,
                 retained=5, full_s=507, policies_per_h=50,
                 control=dict(strict=18000,fall=2200,nonfinite=0,joint_limit=0), by_id={"s": [1,0],"b": [0,0]})
        b = copy.deepcopy(a)
        b.update(t6=250, train_s=40)
        with patch.object(o,"matched",return_value={}):
            self.assertEqual(o.compare_outcomes(a,b)["speed_credit"],2)
            for k,v in (("fall",2201), ("strict",17539), ("joint_limit",1), ("nonfinite",1)):
                c = copy.deepcopy(b)
                c["control"][k] = v
                d = o.compare_outcomes(a,c)
                self.assertIsNone(d["speed_credit"])
                self.assertEqual(d["descriptive_ratio"],2)
            for change in (dict(t6=None), dict(n=6), dict(reproducible=False), dict(available=False)):
                d = o.compare_outcomes(a,dict(b,**change))
                self.assertIsNone(d["speed_credit"])
            d = o.compare_outcomes(a,dict(b,control=dict(b["control"],strict=17540)))
            self.assertEqual(d["speed_credit"],2)
        sample = dict(cases=dict(B1=a,joint=dict(available=False)),
                      versus_joint=dict(B1=dict(speed_credit=None)), calibration={})
        self.assertIn("NA",o.summary_text("delivery",sample))
