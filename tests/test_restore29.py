import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from robofidelity import restore29 as r
from tools import rf_rescue29 as gpu

try:
    import torch as t
except ImportError:
    t=None


class Controls(unittest.TestCase):
    def test_fixed_budget(self):
        for k in r.WINDOWS:
            self.assertEqual(sum(r.size(k,i,256) for i in range(512)),128*512+64*128)
        for k in r.MATCHED:
            self.assertTrue(all(r.size(k,i,64)==128 for i in range(512)))
        for k,(start,count) in r.ADDED.items():
            self.assertEqual(r.size(k,start-1,64),64)
            self.assertEqual(r.size(k,start,64),count)

    def test_each_candidate_gets_its_own_gate(self):
        for name,arms in gpu.SETS.items():
            p=gpu.design(name)
            seen=set()
            for key,q in p.items():
                self.assertTrue(set(q.get("needs",[])+q.get("after",[]))<=seen)
                seen.add(key)
            for a in arms:
                self.assertIn("gate-"+a,p[a]["needs"])
                self.assertEqual(p[a]["updates"],512)
                self.assertEqual(len(p[a]["seeds"]),24)
                self.assertEqual(p["gate-"+a]["needs"],["p1-"+a,"p2-"+a])
                exams=[p[k] for k in p[a+"-report"]["needs"][1:]]
                self.assertEqual([x["step"]for x in exams],list(range(64,513,64)))
                self.assertEqual({x["python"]for x in exams},{"py40"})

    def test_timing_with_quality(self):
        v=gpu.read(gpu.ROOT/"data/review28/v24.json")["cases"]
        a=v["B1"]
        ref=dict(**a["control"],n=6,t6=a["t6"])
        def screen(**row):
            return gpu.assess(dict(ref,**row),ref,v["B0"]["t6"])
        self.assertFalse(screen(t6=3659.52,strict=16319)["quality_and_time_screen"])
        self.assertTrue(screen(t6=3981.,strict=17778)["quality_and_time_screen"])
        self.assertFalse(screen(t6=3982.)["quality_and_time_screen"])
        self.assertIsNone(screen(t6=3500.,n=5)["conditional_ratio"])
        self.assertIsNone(screen(t6=None)["conditional_ratio"])
        self.assertIsNone(screen(t6=3100.,fall=3020)["conditional_ratio"])

    def test_snapshot_comparison(self):
        source=gpu.read(gpu.ROOT/"data/review28/v24.json")["cases"]
        v=source["joint"]
        ref=source["B1"]
        if gpu.stats and t is not None:
            z=gpu.contrast(v,ref)
            self.assertAlmostEqual(z["strict_pp"]["estimate"],-1919*100/23040)

    @unittest.skipUnless(t is not None,"PyTorch integration on D54")
    def test_independent_private_masks_and_swaps(self):
        t.set_num_threads(1)
        ids=[(2319025+i,u) for i,u in enumerate((0,63,127,225,383,384,447,448,511))]
        scores=t.randn(len(ids),512,generator=t.Generator().manual_seed(8321))
        sig=t.randn(scores.shape,generator=t.Generator().manual_seed(6331))
        old=t.tensor([64,128,256]*3)
        base=t.arange(512)[None,:]<old[:,None]
        uniform,_=r.masks(t,"uniform",scores,base,old,ids)
        for arm in sum(gpu.SETS.values(),())+("exercise",):
            mask,q=r.masks(t,arm,scores,base,old,ids,sig)
            self.assertEqual(q.tolist(),[r.size(arm,u,int(x)) for (_,u),x in zip(ids,old)])
            self.assertTrue(bool((mask.sum(1)==q).all()))
            for i,identity in enumerate(ids):
                one,p=r.masks(t,arm,scores[i:i+1],base[i:i+1],old[i:i+1],[identity],sig[i:i+1])
                self.assertTrue(t.equal(mask[i],one[0]))
            if arm in ("swap16","opposite16"):
                self.assertTrue(bool(((mask!=uniform).sum(1)==32).all()))
                sign=1 if arm=="swap16" else -1
                self.assertTrue(bool((sign*((mask.float()-uniform.float())*sig).sum(1)>0).all()))
        p=SimpleNamespace(heading=t.zeros(512))
        s=SimpleNamespace(q=t.zeros(512,19),v=t.ones(512,18))
        v=r.urgency(t,s,p,t.zeros(512,3))
        self.assertEqual(tuple(v.shape),(1,512))
        self.assertTrue(bool((v==2).all()))

class Registration(unittest.TestCase):
    def test_registered_studies(self):
        from tools import rf_drift29,rf_substep29
        current=gpu.read(gpu.ROOT/"config/acceleration.json")["current"]
        plan=current["execution_20261229"]
        def rec(name):
            return gpu.read(gpu.ROOT/f"data/review{name[-2:]}/{name}.json")
        prior=plan["prior"]
        for name in plan["gpu_order"]:
            info=rec(name)
            self.assertEqual(info["gpu_after"],[f"../{prior}/lanes-complete.json#plan","==",rec(prior)["plan"]])
            prior=name
            if name in gpu.SETS:
                p=gpu.design(name)
            elif name in ("drift29","substep29"):
                p=(rf_drift29 if name=="drift29" else rf_substep29).design()
            else:
                continue
            self.assertEqual(info["jobs"],p)
            self.assertEqual(info["order"],list(p))
            self.assertIsNone(info["deadline"])
        self.assertEqual(sum(len(a) for a in gpu.SETS.values()),15)
