"""Short proxy clocks, masks, edge cases and held-identity controls in the cross-robot follow-up."""
from collections import Counter
from importlib.util import find_spec
import unittest

from robofidelity import trigger27 as rule
from tools import rf_trigger27 as runner, rf_batch26 as stages


class Layout(unittest.TestCase):
    def test_private_cpu_only_design(self):
        jobs=runner.design("binding")
        self.assertEqual(Counter(j["kind"] for j in jobs.values()),
                 dict(source=1,guard=2,control=2,label=72,fit=12,train=144,prior=216,report=1))
        self.assertEqual(jobs["source"]["hold"],["../transfer27/lanes-complete.json#plan","==",runner.TRANSFER])
        evidence=stages.read(stages.REPO/"data/review27/cross-training.json")
        self.assertEqual(runner.TRANSFER,evidence["inputs"]["plan"])
        self.assertEqual(runner.ARCHIVE,evidence["members_sha256"])
        self.assertEqual(jobs["report"]["after"],list(jobs)[:-1])
        seen=set()
        for key,j in jobs.items():
            self.assertTrue(j["cpu"] and j["python"]=="py42")
            self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
            seen.add(key)
            if j["kind"]=="train":
                self.assertEqual(len(set(j["panels"])),6)
                self.assertEqual(j["updates"],512)
                self.assertEqual(j["group"],1+int(j["seed"]>2651006))
                deps=[jobs[n] for n in j["needs"] if n.startswith("fit-")]
                self.assertEqual(len(deps),3 if j["arm"] in ("inverse","local8") else 0)
                for fit in deps:
                    self.assertEqual(fit["robot"], j["robot"])
                    self.assertIn(j["seed"],fit["test"])
                    self.assertNotIn(j["seed"],fit["fit"])
        self.assertTrue(set(runner.FRESH).isdisjoint(runner.prior.PANELS))


@unittest.skipUnless(find_spec("numpy"), "native arrays")
class Allocation(unittest.TestCase):
    def test_clock_and_seed(self):
        import numpy as np
        s=runner.SEEDS[0]
        blocks=np.array([rule.choose("coins","",s,0,j) for j in (0,8,16,24)])
        self.assertTrue(np.array_equal(blocks[0],rule.base.choose("random","",s,0,None,None)[0]))
        self.assertEqual(len(np.unique(blocks,axis=0)),4)
        trace=np.repeat(blocks,8,axis=0)
        def packed():
            return np.packbits(trace,bitorder="little").tobytes()
        raw=rule.audit(packed(),1,s)
        self.assertEqual(sum(raw["exposure"]),16)
        self.assertEqual(sum(i*x for i,x in enumerate(raw["exposure"])),16)
        trace[1]=np.roll(trace[1],1)
        self.assertEqual(trace.sum(),128)
        with self.assertRaises(ValueError):
            rule.audit(packed(),1)
        with self.assertRaises(ValueError):
            rule.choose("coins","",s,0,4)

    def test_no_future_force(self):
        import numpy as np
        x=np.zeros((16,103))
        x[7,0]=.8
        x[8,36]=.3125
        z=rule.boundary("g1",x)
        self.assertAlmostEqual(z[7],0.)
        self.assertAlmostEqual(z[8],0.)
        x[0,-1]=1
        with self.assertRaises(ValueError):
            rule.boundary("g1",x)
        p=np.zeros((16,42))
        p[:,-3]=16/80
        p[0,-3]=15/80
        self.assertGreater(rule.boundary("panda",p)[0],rule.boundary("panda",p)[1])

    def test_exact_minibatch_probability(self):
        import numpy as np
        rng=np.random.default_rng(73017)
        lo,hi=rng.normal(size=(2,8,16,5))
        y,c,v,q,values=rule.padded_label(lo,hi)
        self.assertAlmostEqual(float(y[:,1].sum()),0.)
        for i in (0,1,2,110,1819):
            selection=rule.base.subsets()[i].astype(bool)
            z=np.where(selection[None,:,None],hi,lo)
            rho=127/511
            direct=(1-rho)*(z*z).sum()+rho*(z.sum((0,1))**2).sum()
            self.assertAlmostEqual(values[i],direct,places=9)
        with self.assertRaises(ValueError):
            rule.padded_label(lo[:4],hi[:4])

    def test_order_and_sign(self):
        labels={arm:{"per_id":{s:[int(arm=="local8")+16, 0] for s in runner.SEEDS}}
                for arm in (*rule.METHODS,*runner.OLD)}
        q=runner.compare(labels)
        self.assertEqual(set(q),{f"{a}-vs-{b}" for a,b in runner.PAIRS})
        self.assertAlmostEqual(q["local8-vs-refresh"]["success"]["estimate"],100/96)
        self.assertEqual(q["coins-vs-random"]["unsafe"]["delta"],[0]*12)
