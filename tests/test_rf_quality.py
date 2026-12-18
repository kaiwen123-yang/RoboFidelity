"""Offline identity, prefix and algebra checks. No remote access or simulator required."""
from pathlib import Path
import unittest

from tools import rf_quality_probe as probe,rf_quality_report as report
from tools.rf_world_state import load,digest,TEST,DEV

BASE=report.BASE
try:
    import torch as t
    from tools import rf_quality_rules as rules,rf_quality_targets as tg
except ImportError:
    t=None


class Identity(unittest.TestCase):
    def test_manifest(self):
        p=load(BASE/"design.json")
        for k,v in p["inputs"].items():self.assertEqual(digest(probe.ROOT/k),v)
        self.assertEqual(len(probe.cases(p)),368)
        self.assertEqual(len(p["models"]),448)
        self.assertEqual(set(p["development"]),set(DEV))
        self.assertEqual(set(p["test"]),set(TEST))
        self.assertFalse(set(p["fitting_schedules"])&set(p["held_out_schedules"]))
        index=load(BASE/"probe.json")
        self.assertEqual(index["failed"],[])
        self.assertEqual(len(index["records"]),368)
        self.assertEqual(len(index["mapping"]),448)
        for k,w in index["mapping"].items():
            self.assertEqual(p["models"][k]["actor"],p["models"][w]["actor"])

    def test_frozen_labels(self):
        for k,n in (("targets",56),("rank",24),("impact",368)):
            x=load(BASE/(k+".json"))
            self.assertEqual(x["failed"],[])
            self.assertEqual(n,len(x["records"]))
            self.assertEqual(x["source"],digest(probe.ROOT/("tools/rf_quality_"+k+".py")))
        old=load(BASE/"checks/targets-first.json")
        self.assertEqual(len(old["failed"]),56)
        self.assertFalse(old["records"])
        model=load(BASE/"models/quality.json")
        self.assertEqual(model["source"],digest(probe.ROOT/"tools/rf_quality_rules.py"))
        self.assertTrue(all(m["dev"]==81920 for m in model["models"].values()))

    def test_fresh_masks(self):
        for r in load(BASE/"measures.json")["axes"].values():
            self.assertEqual(r["windows"],120)
            self.assertEqual(r["holdout"],61440)
            self.assertEqual(sum(r["counts"].values()),120*32)
            self.assertEqual(sum(int(k)*v for k,v in r["counts"].items()),120*128)
            self.assertTrue(all(0<=m["auc"]<=1 and 0<=m["within_tick"]["auc"]<=1
                                for m in r["metrics"].values()))
        report.check_profile("random",[4]*32)
        report.check_profile("reserve",[0]*4+[4]*24+[8]*4)
        with self.assertRaises(ValueError):report.check_profile("reserve",[0]*5+[4]*22+[8]*5)

    def test_concordance(self):
        from tools.rf_quality_trajectory import concordance,DECISIONS
        x={k:i for i,k in enumerate(DECISIONS)}
        obs={k:10-v for k,v in x.items()}
        self.assertEqual(concordance([(8447,x,obs)])["rate"],1)
        self.assertEqual(concordance([(8447,x,x)])["rate"],0)
        self.assertEqual(concordance([(8447,{k:1 for k in x},obs)])["rate"],.5)


@unittest.skipUnless(t is not None,"Torch optional")
class Interventions(unittest.TestCase):
    def test_dynamic_extremes(self):
        for values in ([0]*32,[16]*32,[0,14]*16,[2]*16+[6]*16):
            b=rules.Bank()
            tape=[b.quota(x) for x in values]
            self.assertEqual(sum(tape),128)
            self.assertEqual(b.remaining,0)
            report.check_profile("reserve",tape)
            with self.assertRaises(ValueError):b.quota(4)

    def test_gae_intervention(self):
        g=t.Generator().manual_seed(123)
        td=t.randn(32,16,dtype=t.float64,generator=g)
        done=t.rand(32,16,generator=g)<.05
        alt=t.randn(32,16,dtype=t.float64,generator=g)
        term=t.rand(32,16,generator=g)<.1
        base=tg.gae(td,done)
        *_,bank=tg.change(base,done,alt,term,[t.ones(512)])
        for idx in (0,16,37,49,62,159,295,511):
            x=td.clone();m=done.clone()
            x.flatten()[idx]=alt.flatten()[idx];m.flatten()[idx]=term.flatten()[idx]
            t.testing.assert_close(tg.gae(x,m).flatten(),bank[idx],rtol=1.e-12,atol=1.e-11)

    def test_confidence_gate(self):
        event=t.zeros(16);event[0]=1
        td=-t.arange(16,dtype=t.float32)
        voters=t.zeros(4,16);voters[:,9]=2;voters[-1,9]=-1
        m,moved=rules.guard(event,td,voters)
        self.assertFalse(moved);self.assertTrue(m[0])
        voters[-1,9]=1
        m,moved=rules.guard(event,td,voters)
        self.assertTrue(moved and m[0] and m[9]);self.assertEqual(int(m.sum()),4)


if __name__=="__main__":
    unittest.main()
