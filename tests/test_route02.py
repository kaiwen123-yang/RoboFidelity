from pathlib import Path
import unittest

from tools import rf_anchor02 as fresh, rf_isolate02 as pair, rf_lean02 as lean
from tools.rf_reconcile26 import STEPS
from tools.rf_pool import read


class PairedRuns(unittest.TestCase):
    def test_v3_blocks(self):
        for i,ids in fresh.NEW.items():
            self.assertEqual(len(set(ids)),24)
            self.assertFalse(set(ids)&set(pair.b.relay.IDS))
            for mode,parts,width in [("B0",6,1),("B1",1,8),("V24",1,24)]:
                jobs=fresh.design(i,mode)
                waves=jobs[mode]["waves"]
                self.assertEqual(len(waves),parts)
                self.assertTrue(all(len(row)==width for group in waves for row in group))
                self.assertEqual([s for wave in waves for row in wave for s in row], list(ids))
                self.assertEqual([v["step"] for v in jobs.values() if v["kind"]=="judge"],list(STEPS))
                self.assertTrue(all(v["python"]=="py40" for v in jobs.values()))
        self.assertFalse(set(fresh.NEW[1])&set(fresh.NEW[2]))

    def test_matched(self):
        plan=read(Path("data/review30/anchor30.json"))["plan"]
        jobs=lean.design(plan)
        self.assertEqual(len(jobs),41)
        for mode in lean.NAMES:
            self.assertIn("gate-"+mode,jobs[mode]["needs"])
            self.assertEqual(jobs[mode]["calibration"],"none")
            self.assertEqual(jobs[mode]["updates"],512)
            self.assertEqual(jobs[mode]["seeds"], list(pair.b.relay.IDS))
            self.assertEqual([jobs[k]["step"] for k in jobs[mode+"-report"]["needs"][1:]],list(STEPS))
        self.assertEqual(pair.b_seed(512),2319026)
        self.assertEqual(pair.b_seed(512*24-1),2319048)
        d=pair.design(plan)
        self.assertEqual(d["record"]["reference"],plan)
        self.assertEqual(d["record"]["actions"],32)
        for mode in pair.STACKS:
            self.assertEqual(d[mode]["needs"],["record"])
            self.assertEqual(d[mode]["python"],"py40" if "40" in mode else "py42")
        for design in (d,jobs):
            seen=set()
            for k,v in design.items():
                self.assertTrue(set(v.get("needs",[])+v.get("after",[]))<=seen)
                seen.add(k)
