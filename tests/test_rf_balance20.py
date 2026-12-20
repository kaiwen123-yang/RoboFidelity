"""Offline invariants for Go2 balance trials. No training or credentials."""
from pathlib import Path
import hashlib
import json
import importlib.util
import unittest

from robofidelity import balance20 as b, behavior

REPO=Path(__file__).resolve().parents[1]
DATA=REPO/"data/balance20"


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


class Design(unittest.TestCase):
    def test_sources(self):
        plan=json.loads((DATA/"design.json").read_bytes())
        for p,h in plan["programs"].items():self.assertEqual(digest(REPO/p),h,p)
        self.assertEqual(plan["forecast"],digest(DATA/"decision.json"))
        self.assertEqual(plan["preflight"],digest(DATA/"preflight.json"))
        self.assertEqual(plan["waves"],b.schedule())
        self.assertEqual(plan["order"],list(b.schedule()))
        self.assertEqual(len(plan["order"]),48)
        m=json.loads((DATA/"decision.json").read_bytes())
        self.assertEqual(len(m["panels"]),48)
        self.assertEqual(m["trained"],list(range(941001,941017)))
        for pair in m["selectors"].values():
            for name,net in pair.items():
                self.assertNotIn(22,net["used"])
                self.assertEqual(net["positions"],61440)
                self.assertEqual(len(net["beta"]),len(net["used"])+96)

    def test_grid(self):
        schedule=b.schedule()
        fresh={s for v in schedule.values() for s in v["seeds"]}
        self.assertEqual(len(fresh),32)
        self.assertFalse(set(range(941001,941065))&fresh)
        for i,arms in enumerate((b.GRID,b.GRID[::-1],b.PRIMARY[3:]+b.PRIMARY[:3],(b.PRIMARY[3:]+b.PRIMARY[:3])[::-1])):
            block=[v for v in schedule.values() if v["cohort"]==i]
            self.assertEqual([v["arm"] for v in block],list(arms))
            self.assertEqual(len(set(tuple(v["seeds"]) for v in block)),1)
            for arm in arms:
                self.assertEqual(behavior.substeps(arm,512),524288000 if arm.startswith("L_") else 838860800)
        self.assertEqual(len(b.GRID),18)

    def test_pilot(self):
        d=json.loads((DATA/"preflight.json").read_bytes())
        self.assertTrue(d["solo_masks"] and d["solo"]["weights"])
        for p in d["pilot"].values():
            self.assertEqual(p["updates"],4)
            for r in p["per_seed"]:
                self.assertAlmostEqual(sum(r[1:4]),128.)
                self.assertEqual(r[7],0.)
                self.assertTrue(0<=r[15]<=1)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch allocator tests on D54")
    def test_allocation(self):
        import torch as t
        gen=t.Generator().manual_seed(952)
        e=t.zeros(8,512)
        for i,n in enumerate((0,1,63,64,127,128,129,512)):
            e[i,:n]=1
            e[i,:n//2]=2
        risk=t.randn(e.shape,generator=gen)
        noise=t.rand(e.shape,generator=gen)
        adaptive=t.arange(8)[:,None]%3+1
        for name in [*b.RATIOS,"adapt"]:
            core,priority,uniform=b.allocate(e,risk,noise,name,adaptive)
            all_slots=core|priority|uniform
            self.assertTrue(bool((all_slots.sum(1)==128).all()))
            self.assertFalse(bool(((core&priority)|(core&uniform)|(priority&uniform)).any()))
            limit=0 if name=="none" else 64 if name=="cap" else 128
            self.assertTrue(t.equal(core.sum(1),(e>0).sum(1).clamp(max=limit)))
            f=adaptive.flatten() if name=="adapt" else b.RATIOS[name]
            self.assertTrue(t.equal(priority.sum(1),(128-core.sum(1))*f//4))
            for i in range(8):
                solo=b.allocate(e[i:i+1],risk[i:i+1],noise[i:i+1],name,adaptive[i:i+1])
                for target,v in zip((core,priority,uniform),solo):self.assertTrue(t.equal(target[i],v[0]))
            if limit==128:
                baseline=b.ranks(e+noise*.001)<128
                self.assertTrue(t.equal(core,baseline&(e>0)))
