"""Offline checks for the per-world interventions. No assets or simulator needed."""
import json
from pathlib import Path
import unittest
from tools import rf_world_state as st

ROOT=st.ROOT
BASE=ROOT/"data/worlds"
try:
    import torch as t
    from tools import rf_world_rank as rank
except ImportError:
    t=None


class Design(unittest.TestCase):
    def test_inputs(self):
        p=st.load(BASE/"design.json")
        self.assertEqual(p["checkpoint_source"],st.digest(ROOT/"data/six/training/high-512.json"))
        for k,v in p["inputs"].items():
            self.assertEqual(st.digest(ROOT/k),v)
        self.assertTrue(set(p["dev"]).isdisjoint(p["test"]))
        self.assertEqual(p["dev"]+p["test"],list(st.SEEDS))
        self.assertEqual(p["worlds"],16)
        self.assertEqual(p["selected"],4)
        self.assertEqual(p["starts"],list(st.STARTS))
        for k,(steps,tol) in st.PHYSICS.items():
            self.assertEqual(p["physics"][k],[steps,tol])
        trial=st.load(BASE/"checks/8441-64-0.json")
        self.assertEqual(trial["design"],st.digest(BASE/"design.json"))
        self.assertTrue(trial["trial"])
        self.assertEqual(trial["warnings"],0)
        self.assertEqual(trial["parent_repeats"],64)

    def test_identity(self):
        ids={st.key(s,u,p) for s in st.SEEDS for u in st.UPDATES for p in (0,1)}
        self.assertEqual(len(ids),64)
        self.assertEqual(len(ids)*st.N*32*len(st.STARTS),163840)


@unittest.skipUnless(t is not None,"Torch unavailable")
class Quotas(unittest.TestCase):
    def test_equal_mask(self):
        m=rank.mask(t.zeros(32,16))
        self.assertTrue(m[:,:4].all() and not m[:,4:].any())
        self.assertTrue((rank.random_mask(8445,64,1,64,0).sum(1)==4).all())
        src=(t.zeros(32,16,5),t.zeros(32,16,6),t.zeros(32,16,dtype=t.bool))
        hi=tuple(t.ones_like(x) for x in src)
        p,l,d=rank.mix(src,hi,m)
        self.assertEqual((int(p.sum()),int(l.sum()),int(d.sum())),(640,768,128))
        m[0,0]=False
        with self.assertRaises(ValueError):
            rank.mix(src,hi,m)

    def test_predecision_only(self):
        with self.assertRaises(ValueError):
            rank.features({"H_force":t.zeros(1)},None)

    def test_cut_at_terminal(self):
        x=t.zeros(32,16,5)
        x[2,:,0]=1
        d=t.zeros(32,16,dtype=t.bool)
        d[1,0]=True
        y,*_=rank.pr.advantages(dict(old=t.zeros(32,16)),(x,t.zeros(32,16,6),d))
        self.assertEqual(float(y[0]),0)
        self.assertGreater(float(y[1]),0)


if __name__=="__main__":
    unittest.main()
