import unittest
from collections import Counter
from tools import rf_tenure26 as study


class Tenure(unittest.TestCase):
    def test_inputs(self):
        jobs=study.design()
        self.assertEqual(Counter(r["kind"] for r in jobs.values()),
                         dict(label=48,fit=6,paired=72,screen=72))
        self.assertFalse(set(study.CASES)&set(study.v.TRAIN))
        for k,r in jobs.items():
            self.assertTrue(r["cpu"])
            if r["kind"]=="fit":
                self.assertEqual([jobs[p]["seed"] for p in r["needs"]],list(study.v.TRAIN))
            if r["kind"]=="paired":
                self.assertEqual([jobs[p]["dt"] for p in r["needs"]],[.4,1.])
                self.assertEqual({jobs[p]["age"] for p in r["needs"]},{r["age"]})
            if r["kind"]=="screen":
                self.assertEqual(jobs[r["needs"][0]]["age"],448)

    def test_refresh(self):
        self.assertEqual([study.duration(a) for a in study.ARMS[1:]],[1,1,1,8,8,8,32,32,32,32])
        with self.assertRaises(ValueError):
            study.duration("low")
        with self.assertRaises(ValueError):
            study.duration("future32")

    def test_same_world_budget(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("PyTorch on D54")
        gen=t.Generator().manual_seed(31)
        f=t.randn(512,28,generator=gen)
        f[:,0]=(t.arange(512)<120).float()
        self.assertEqual(study.basis(f).shape,(512,110))
        models={n:dict(mean=t.zeros(28),sd=t.ones(28),beta=t.randn(110,2,generator=gen,dtype=t.float64))
                for n in (8,32)}
        noise=t.rand(32,512,generator=gen)
        for a in study.ARMS[1:]:
            step=study.duration(a)
            seq=[]
            for j in range(32):
                if j%step==0:
                    take=study.mask(t,a,f,noise[j],j,2319025,models)
                if a.startswith("walk"):
                    self.assertTrue(bool(take[:120].all()))
                seq.append(take)
            total=int(t.stack(seq).sum())
            self.assertEqual(total,32*128)
            if a!="periodic":
                self.assertTrue(all(int(m.sum())==128 for m in seq))
