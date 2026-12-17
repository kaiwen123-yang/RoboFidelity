"""Boundary cases for predeclared Go2 gates, paired accounting and censoring."""
from copy import deepcopy
import unittest

from tools.rf_six_report import qualify_row, compare, passing, first_pair, SEEDS


class ReportTests(unittest.TestCase):
    def test_threshold(self):
        self.assertTrue(passing([256,280,280],11))
        self.assertFalse(passing([256,279,280],11))
        self.assertFalse(passing([255,320,320],0))
        self.assertFalse(passing([300,300,300],12))
        with self.assertRaises(ValueError):
            passing([321,300,300],0)

    def test_confirm(self):
        self.assertIsNone(first_pair({512:True}))
        self.assertIsNone(first_pair({128:True,256:True}))
        self.assertEqual(first_pair({128: True,192: True,256: True}),[128,192])
        self.assertEqual(first_pair({448: True,512: True}),[448,512])

    def test_compact_rows(self):
        one=(1).to_bytes(40,"little").hex()
        full="ff"*40
        masks={k:full for k in ("full","before","dense_settled","speed","progress","position_ok")}
        masks["exchange_joint"]=one
        good=dict(first=[600]*384,reason=[0]*384,all384=dict(n=384,completed=384,failed=0,fall=0,
                  joint_limit=0,nonfinite=0),strict=1,mask=masks,groups=[1,0,0,0,0],
                  hashes={str(i):"ff"*32 for i in range(7)},exchange=[1]+[0]*319,obs_verified=384*600,
                  max_target_error_rad=0.,counts=dict({k:320 for k in masks},exchange_joint=1,switch=1))
        qualify_row(good)
        for key in ("dense_settled","before","speed","position_ok","progress"):
            bad=deepcopy(good)
            bad["mask"][key]="00"*40
            with self.assertRaises(ValueError):
                qualify_row(bad)
        for key in ("first","exchange"):
            bad=deepcopy(good)
            bad[key][0]=0
            with self.assertRaises(ValueError):
                qualify_row(bad)

    def test_seed_pairing(self):
        x={s:dict(passed=912,fall=12) for s in SEEDS}
        y={s:dict(passed=816,fall=22) for s in reversed(SEEDS)}
        res=compare(x,y)
        self.assertEqual(res["delta_pp"]["mean"],10.)
        self.assertEqual(res["bootstrap_95_pp"],[10.,10.])
        self.assertEqual(res["won"],8)
        self.assertLess(res["fall_delta_pp"]["mean"],0.)
