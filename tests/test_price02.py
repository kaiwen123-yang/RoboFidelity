import json
import unittest
from robofidelity import price02 as p
from tools import rf_price02 as exp

try:
    import numpy as np
except ImportError:
    np=None


class PriceTest(unittest.TestCase):
    def test_price_and_abstention(self):
        self.assertEqual(p.penalty([1.,2.,3.]),0.)
        self.assertAlmostEqual(p.penalty([2.,2.,5.]),.5)
        self.assertEqual(p.select("value",1.,.2,2.,.5,1),0)
        self.assertEqual(p.select("priced",1.,.2,2.,.5,1),-1)
        self.assertEqual(p.select("priced",1.,.2,2.,.1,1),0)
        self.assertEqual(p.select("priced",.4,.2,0.,0.,1),-1)
        with self.assertRaises(ValueError):
            p.penalty([1.,float('nan'),3.])

    def test_registered_cost_dependencies(self):
        for name in ("price02","repack02"):
            jobs=exp.design(name,"r","u","f")
            seen=set()
            for key,j in jobs.items():
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                seen.add(key)
                if j["kind"] in ("train","pilot"):
                    self.assertEqual("cost" in j["needs"],j["mode"]=="priced")
                    self.assertEqual(j["interval"],8)
                    if name=="price02" and j["kind"]=="train":
                        self.assertEqual("equal-report" in j["needs"],key!="equal")
            self.assertEqual(jobs["report"]["after"],list(jobs)[:-1])

    @unittest.skipIf(np is None,"optional NumPy")
    def test_no_borrowing_and_midblock_restore(self):
        x=np.linspace(0,1,512)
        seed=983
        for rule in p.METHODS:
            cls=p.rule(rule,.15)
            controller=cls(512,128,12)
            copy=None
            ref=p.BASE(512,128,12)
            counts=[]
            rng=np.random.default_rng(29)
            for u in range(512):
                if u==256:
                    copy=cls.restore(json.loads(json.dumps(controller.state())))
                choices=[]
                for part in range(4):
                    key=p.model.key("gpu",seed,u,part*8)
                    d=controller.decide(x,key,"signed")
                    expected=ref.decide(x,key,"signed")
                    np.testing.assert_array_equal(d.fine,expected.fine)
                    np.testing.assert_array_equal(d.low,expected.low)
                    if rule=="equal":
                        np.testing.assert_array_equal(d.mask,expected.mask)
                    choices.append(int(d.mask.sum()))
                    if copy is not None:
                        alternate=copy.decide(x,key,"signed")
                        np.testing.assert_array_equal(d.mask,alternate.mask)
                self.assertEqual(len(set(choices)),1)
                counts.append(choices[0])
                delta=rng.normal(size=(4,12))
                controller.commit(delta)
                ref.commit(delta)
                if copy is not None:
                    copy.commit(delta)
                    self.assertEqual(controller.state(),copy.state())
            self.assertEqual(sum(counts),512*128)
            self.assertEqual(sum(counts[:12]),12*128)
            self.assertTrue(all(sorted(counts[i:i+3]) in ([64,64,256],[128]*3)
                                for i in range(6,510,3)))
            if rule in ("cycle","lottery"):
                self.assertEqual(counts.count(256),168)
            if rule=="equal":
                self.assertEqual(set(counts),{128})
