"""Private cross-fitted budgets, score algebra and identity-level control checks."""
from __future__ import annotations

from collections import Counter
import importlib.util
import itertools
import unittest

from robofidelity import transfer27 as x
from tools import rf_transfer27 as w


class Transfer(unittest.TestCase):
    def test_design(self):
        jobs=w.design()
        self.assertEqual(Counter(j["kind"] for j in jobs.values()),
            dict(source=1,release=1,guard=4,label=72,train=168,basic=2,fixed=48,fit=12,report=1))
        self.assertEqual(jobs["release"]["hold"],["../history27/lanes-complete.json#plan","==",w.HISTORY])
        self.assertEqual(jobs["report"]["after"],list(jobs)[:-1])
        previous=set()
        for k,j in jobs.items():
            self.assertTrue(j["cpu"] and j["python"]=="py42")
            self.assertTrue(set(j.get("needs",[]))<=previous)
            self.assertTrue(set(j.get("after",[]))<=previous)
            previous.add(k)
            if j["kind"]=="train":
                self.assertEqual(j["updates"],512)
                self.assertEqual(j["points"],[64,256,448,512])
                self.assertEqual(len(set(j["panels"])),4)
                self.assertIn(j["seed"],w.SPLIT[j["group"]])
                fits=[jobs[t] for t in j["needs"] if t.startswith("fit-")]
                self.assertEqual(len(fits),3 if j["arm"] in x.LEARNED else 0)
                for u in fits:
                    self.assertEqual(u["robot"],j["robot"])
                    self.assertIn(j["seed"],u["test"])
                    self.assertNotIn(j["seed"],u["fit"])
                    self.assertTrue(set(u["test"]).isdisjoint(u["fit"]))
        self.assertEqual(x.age(160),64)
        self.assertEqual(x.age(161),256)
        self.assertEqual(x.age(352),256)
        self.assertEqual(x.age(353),448)
        self.assertEqual(w.WORLD_WORK,262144)

    def test_bin_edges(self):
        def panel(amps):
            return dict(result=dict(trials=48,hold=[0,9,10,15]*12,success=24,unsafe=3),strength=amps*16,
                        failed_at=[21,22,27]+[-1]*45)
        q,passes=w.collapse("g1",[panel([65,125,126])]*2)
        self.assertEqual(sum(passes),48)
        self.assertEqual(q["timing"],[2,2,2])
        self.assertEqual(q["bins"],[[32,16,2]]*3)
        y=panel([12,24,25])
        y["failed_at"][:3]=[15,16,46]
        self.assertEqual(w.collapse("panda",[y,y])[0],q)


@unittest.skipUnless(importlib.util.find_spec("numpy"),"numeric property tests also run on D54")
class Score(unittest.TestCase):
    def test_quadratic_and_exchange(self):
        import numpy as np
        rng=np.random.default_rng(73)
        lo,hi=rng.normal(size=(2,2,4,3))
        y,c,v,q,objective=x.label(lo,hi,quota=2,mini=4)
        perms=list(itertools.combinations(range(8),4))
        masks=x.subsets(4,2)
        direct=[]
        for z in masks:
            scores=np.where(z[None,:,None],hi,lo).reshape(8,3)
            total=scores.sum(0)
            values=[]
            for indices in perms:
                a=scores[list(indices)].sum(0)
                b=total-a
                values.append(a@a+b@b)
            direct.append(np.mean(values))
        self.assertTrue(np.allclose(direct,objective,rtol=1e-13))
        for i in range(4):
            absent=objective[masks[:,i]==0].mean()
            present=objective[masks[:,i]==1].mean()
            self.assertAlmostEqual(y[i,1],(absent-present)*4/np.mean(direct))
        self.assertAlmostEqual(y[:,1].sum(),0.)
        self.assertTrue(np.allclose(x.label(lo,lo,2,4)[0],0))
        self.assertEqual(x.subsets().shape,(1820,16))
        self.assertTrue((x.subsets().sum(0)==455).all())

    def test_exact_private_quota(self):
        import numpy as np
        for seed in (1,2,7):
            plans=[x.choose(m,"g1",seed,64,None,None) for m in ("random","periodic","stagger")]
            self.assertTrue(all(p.shape==(32,16) and p.sum()==128 for p in plans))
            self.assertTrue((plans[0]==plans[0][:1]).all())
            self.assertTrue((plans[1].sum(1)[::4]==16).all())
            self.assertTrue((plans[2].sum(1)==4).all())
            self.assertTrue((plans[2].sum(0)==8).all())
            self.assertTrue(np.array_equal(plans[0],x.choose("random","g1",seed,64,None,None)))

    def test_numeric_cases(self):
        import numpy as np
        z=np.zeros((2,4,3))
        self.assertTrue((x.label(z,z,2,4)[0]==0).all())
        low=z.copy()
        low[:,0,0]=1.
        hi=z.copy()
        hi[:,1,0]=1.
        scores=x.label(low,hi,2,4)[0]
        self.assertGreater(scores[0,1],scores[1,1])
        self.assertLess(scores[1,0],0)
        with self.assertRaises(ValueError):
            x.label(z,z,2,3)
        with self.assertRaises(ValueError):
            x.subsets(16,16)
        reg=x.fit(np.ones((32,4)),np.zeros((32,2)))
        self.assertTrue((x.predict(reg,np.zeros((16,4)))==0).all())
        xx=np.ones((32,4))
        xx[0,0]=np.nan
        with self.assertRaises(ValueError):
            x.fit(xx,np.ones((32,2)))
