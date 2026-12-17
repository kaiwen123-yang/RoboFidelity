"""Standard-library checks for causal allocation and the signed campaign."""
import json
import math
from pathlib import Path
import unittest
from robofidelity.six import ARMS, SEEDS, ROOT, Scheduler, digest, quota
from tools.rf_six_campaign import ORDER, TRAIN


class SixArm(unittest.TestCase):
    def test_quota(self):
        for arm in ARMS:
            for seq in (range(32),range(31,-1,-1),[0]*32,[1]*32):
                s=Scheduler(arm,0)
                for i in range(10):
                    trace=[s.take(x) for x in seq]
                    self.assertEqual(sum(trace),quota(arm))
                    self.assertEqual(s.world_steps,(i+1)*(32+quota(arm))*50)
                    if arm=="periodic":
                        self.assertEqual(s.blocks[-1]["fine"],list(range(0,32,4)))

    def test_no_future(self):
        for arm in ("event","learning"):
            for count in range(32):
                a,b=Scheduler(arm,0),Scheduler(arm,0)
                self.assertEqual([a.take(j) for j in range(32)][:count],
                                 [b.take(j if j<count else 0) for j in range(32)][:count])
            for bad in (None,math.nan,math.inf,-1):
                with self.assertRaises(ValueError):
                    Scheduler(arm,0).take(bad)

    def test_preflight(self):
        data=ROOT/"data/six"
        initial=json.loads((data/"preflight.json").read_bytes())
        protocol=json.loads((data/"campaign.json").read_bytes())
        self.assertCountEqual(ORDER,ARMS)
        self.assertEqual(protocol["order"],list(ORDER))
        self.assertEqual(protocol["seeds"],list(SEEDS))
        self.assertEqual(protocol["engine"],digest(TRAIN))
        self.assertEqual(protocol["launcher"],digest(ROOT/"tools/rf_six_campaign.py"))
        self.assertEqual(protocol["update_count"],512)
        self.assertEqual(len(initial["paired_fields"]),9)
        self.assertTrue(all(initial["paired_fields"].values()))
        self.assertGreater(initial["planned_truncations"],0)
        self.assertEqual(len({x["initial_sha256"] for x in initial["initial"].values()}),8)
        self.assertEqual([x["arm"] for x in initial["pilot"]],list(ARMS))
        for probe in initial["pilot"]:
            self.assertEqual(probe["source"]["rule"],digest(ROOT/"robofidelity/six.py"))
            self.assertEqual(probe["fine_ticks"],probe["updates"]*quota(probe["arm"]))
            self.assertEqual(set(probe["actor"]),set(initial["initial"]))
