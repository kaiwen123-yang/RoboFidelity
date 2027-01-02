from __future__ import annotations

import itertools
import unittest

from robofidelity import credit02 as c
from tools import rf_cross02 as cross

try:
    import numpy as np
except ImportError:
    np=None


@unittest.skipIf(np is None,"optional NumPy")
class CreditTest(unittest.TestCase):
    def test_design_expectation(self):
        # Exhaust the random probe assignment, with both signs in the response.
        n=8
        group=c.quantiles(np.arange(n))
        fine=np.arange(-4,4)[:,None].astype(float)
        low=(np.arange(n)%3)[:,None].astype(float)
        samples=[]
        for i in range(n):
            for j in itertools.combinations([v for v in range(n) if v!=i],3):
                actual=low.copy()
                actual[i]=fine[i]
                samples.append(c.contrast(actual,group,np.array([i]),np.array(j)))
        goal=np.stack([(fine-low)[group==b].mean(0) for b in range(4)])
        np.testing.assert_allclose(np.mean(samples,0),goal,atol=1.e-13)
        with self.assertRaises(ValueError):
            c.contrast(low,group,np.array([0]),np.array([0,1,2]))

    def test_terminal_and_mask(self):
        z=np.ones((4,3,1))
        x=np.zeros((4,3))
        t=x.astype(bool)
        t[1]=True
        r=x.copy()
        r[1]=2
        r[2]=1
        boot=x.copy()
        boot[1]=10
        labels=c.contribution(z,x,r,t,t,boot)
        np.testing.assert_allclose(labels,(3+2*.99*.95)/4)
        live=np.ones_like(t)
        live[0]=False
        np.testing.assert_allclose(c.contribution(z,x,r,t,t,boot,live),.75)
        with self.assertRaises(ValueError):
            c.contribution(z,x,r,t,~t,boot)

    def test_private_decisions(self):
        for n,k in ((16,4),(512,128),(1024,128)):
            q=c.Credit(n,k,2)
            sig=np.linspace(1,0,n)
            for u in range(8):
                seed=c.key(471,u)
                branches=[q.decide(sig,seed,t) for t in c.ARMS]
                before=q.state()
                for choice in branches:
                    self.assertEqual(choice.mask.sum(),k)
                    if len(choice.low):
                        self.assertTrue(choice.mask[choice.fine].all())
                        self.assertFalse(choice.mask[choice.low].any())
                        np.testing.assert_array_equal(choice.fine,branches[0].fine)
                if u<c.WARM:
                    np.testing.assert_array_equal(branches[0].mask,branches[3].mask)
                self.assertEqual(before,q.state())
                rows=[(branches[0],np.stack([sig,sig*sig],1))]
                m=q.observe(rows)
                alt=c.Credit.restore(before)
                alt.commit(m)
                self.assertEqual(q.state(),alt.state())
                np.testing.assert_array_equal(q.decide(sig,seed,"signed").mask,alt.decide(sig,seed,"signed").mask)
                with self.assertRaises(ValueError):
                    q.decide(sig*np.nan,seed,"signed")

    def test_direction(self):
        a=np.array([[3.],[-4.],[2.],[7.]])
        z=c.signed_scores(np.stack([a,a]))
        self.assertLess(z[1],0)
        self.assertGreater(z[0],0)
        self.assertGreater(z[3],z[0])

    def test_future_not_visible(self):
        sig=np.random.default_rng(132).normal(size=(8,4,16))
        mm=np.ones((8,4,3))
        first,s=cross.replay_masks(8,3,193,"g1","signed",sig,mm)
        mm[-1,0]=-2000
        second,other=cross.replay_masks(8,3,193,"g1","signed",sig,mm)
        self.assertEqual(first,second)
        self.assertNotEqual(s,other)
        self.assertEqual(len(first),8*64)
        self.assertIn("exposure",cross.old.policy.audit(first,8))


class FullCpu(unittest.TestCase):
    def test_paired_roster(self):
        jobs=cross.design()
        self.assertTrue(all(j["cpu"] for j in jobs.values()))
        self.assertFalse(set(cross.SEEDS)&set(cross.old.SEEDS))
        self.assertFalse(set(cross.SCENES)&set(cross.old.PANELS))
        self.assertEqual(sum(j["kind"]=="train" for j in jobs.values()),432)
        self.assertEqual(sum(j["kind"]=="pair" for j in jobs.values()),48)
        for j in jobs.values():
            if j["kind"]=="pair":
                self.assertEqual([jobs[k]["arm"] for k in j["needs"]],list(cross.MODES))
            if j["kind"]=="train":
                self.assertEqual(j["updates"],512)
                self.assertEqual(j["panels"],list(cross.SCENES))
