import unittest
from types import SimpleNamespace
from tools import rf_twin02 as device
from robofidelity import twin02 as t2
try:
    import torch as t
except ImportError:
    t=None


class Probes(unittest.TestCase):
    def test_plan(self):
        jobs=device.design("a","b")
        seen=set()
        for k,j in jobs.items():
            self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
            seen.add(k)
            if j["kind"]=="train":
                self.assertEqual(j["interval"],8)
                self.assertEqual(j["updates"],512)
                self.assertEqual("neutral-report" in j["needs"],k!="neutral")
        self.assertEqual(len(jobs),67)
        self.assertEqual(512*4*24*64*20*128,512*24*512*32*40)

    @unittest.skipIf(t is None,"torch needed")
    def test_only_paired_rows(self):
        import numpy as np
        wrk=t2.Twin("paired")
        n=512
        old=t.zeros((1,32,n))
        z=t.ones((32,1,n,12))
        rows=[]
        for j in range(0,32,8):
            ids=t.arange(64)
            value=t.zeros(n)
            value[ids]=2.
            rows.append((j,ids,(value,t.zeros(n,dtype=t.bool),t.zeros(n,dtype=t.bool),t.zeros(n))))
        wrk.active=SimpleNamespace(held=rows.copy(),n=n)
        batch=[None]*3+[old,old,old.bool(),old.bool(),old]
        result=wrk.labels(t,z,batch,8)
        self.assertEqual(result.shape,(1,4,512,12))
        np.testing.assert_equal(result[0,:,:64],-2.)
        np.testing.assert_equal(result[0,:,64:],0.)
        rows[-1][2][0][501]=.1
        wrk.active=SimpleNamespace(held=rows.copy(),n=n)
        with self.assertRaises(ValueError):
            wrk.labels(t,z,batch,8)

    @unittest.skipIf(t is None,"torch needed")
    def test_native_reward_code_is_pure_on_caller(self):
        from tools import rf_wide as wide
        from p06.support import Evidence
        from p07.objectives import Rewards
        n=512
        class Stub:
            def observe(self,next_cmd):
                return self.sim.q
            def command(self,plan,clock):
                return clock
            def lanes(self,x):
                return x.view(1,n,-1)
        w=Stub()
        w.hist=Evidence(n,"cpu")
        w.shape=Rewards(n,"cpu")
        w.bank=SimpleNamespace(run=lambda name,x:x[:,:,:1])
        w.heading,w.gyro,w.phase=[t.zeros(n) for _ in range(3)]
        w.ref=t.zeros(n,2)
        w.clock=t.zeros(n,dtype=t.long)
        w.horizon=t.ones_like(w.clock)*600
        w.last=t.zeros(n,12)
        w.PHASE=.01
        w.plan=None
        actual=SimpleNamespace(q=t.zeros(n,19),v=t.zeros(n,18),trace=t.zeros(10,n,4),xy=t.zeros(10,n,2),
                               jlo=t.zeros(12)-1., jhi=t.zeros(12)+1.)
        actual.q[:,2]=.29
        actual.q[:,3]=1.
        alt=SimpleNamespace(q=actual.q[:64].clone(),v=actual.v[:64].clone(),
                            trace=actual.trace[:,:64].clone(),xy=actual.xy[:,:64].clone())
        alt.q[:,2]=.08
        temp=t2.fork(w,actual,alt,t.arange(64))
        r,term,done,boot,bad=t2.scoring(wide)(temp,temp.sim,t.zeros(n,3),t.zeros(n,12))
        self.assertFalse(bad.any())
        self.assertEqual(int(term.sum()),64)
        self.assertTrue(t.equal(term,done))
        self.assertTrue((r[:64]<r[64]).all())
        self.assertTrue((temp.clock==1).all())
        self.assertFalse(w.clock.any())
        self.assertFalse(w.shape.held.any())
        self.assertTrue((actual.q[:,2]==.29).all())
