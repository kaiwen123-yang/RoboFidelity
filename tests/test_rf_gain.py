"""Offline controls for causal and same-budget comparisons across optimization orders."""
from pathlib import Path
import unittest

from tools.rf_gain_queue import ROOT,UPDATES,DEV,TEST,tasks,key,load,digest
try:
    import torch as t
    from tools import rf_gain_rules as rules,rf_gain_labels as lab,rf_gain_fit as fit
except ImportError:
    t=None

BASE=ROOT/"data/gain"


class Registry(unittest.TestCase):
    def test_split(self):
        spec=load(BASE/"design.json")
        for rel,h in spec["inputs"].items():
            self.assertEqual(digest(ROOT/rel),h)
        self.assertEqual(set(DEV)&set(TEST),set())
        self.assertFalse(set(spec["test_updates"])&set(spec["development_updates"]))
        self.assertFalse(set(spec["fit_orders"])&set(spec["test_orders"]))
        self.assertEqual(len(set(spec["fit_orders"]+spec["test_orders"])),10)
        for group in ("collect","labels"):
            r=load(BASE/(group+".json"))
            self.assertEqual(r["failed"],[])
            self.assertEqual(set(r["records"]),{key(*v) for v in tasks(group)})
            self.assertEqual(r["design"],digest(BASE/"design.json"))
        model=load(BASE/"models/gain.json")
        self.assertEqual(model["source"],digest(ROOT/"tools/rf_gain_fit.py"))
        self.assertEqual(model["rules"],digest(ROOT/"tools/rf_gain_rules.py"))
        self.assertEqual(model["labels"],digest(BASE/"labels.json"))
        self.assertEqual(model["dev"],list(DEV))
        self.assertEqual(model["orders"],spec["fit_orders"])
        for arm in model["fit"].values():
            self.assertEqual((arm["single"],arm["portfolios"],arm["predecision"]),(2560,2080,81920))
        for u in spec["test_updates"]:
            self.assertEqual(load(BASE/f"bundles/gain-{u}.json")["files"],17)

    def test_original_training(self):
        d=ROOT/"data/stages"
        r=load(d/"full/finished.json")
        self.assertEqual(r["failed"],[])
        self.assertEqual(set(r["records"]),set(load(d/"design.json")["order"]))
        for k,h in r["records"].items():
            self.assertEqual(digest(d/"records"/(k+"-512.json")),h)


@unittest.skipUnless(t is not None,"Torch optional")
class Arithmetic(unittest.TestCase):
    def test_factorial(self):
        args=(8447,320,3,224)
        home=lab.random_mask(*args,0)
        positions,other=lab.factorial(home,*args)
        self.assertEqual(len(other),24)
        self.assertEqual({i//4 for i,a,b,c,d in positions},set(range(8)))
        for i,a,b,c,d in positions:
            self.assertEqual(len({a,b,c,d}),4)
            x,y,xy=(other[str(i)+key] for key in ("a","b","ab"))
            self.assertTrue(t.equal(xy,home ^ x ^ y))
            for v in (x,y,xy):
                self.assertTrue(t.equal(v,lab.unpack(lab.pack(v))))
                self.assertEqual(int(v.sum()),128)
        bad=home.clone()
        bad[0,:]=True
        with self.assertRaises(ValueError):lab.pack(bad)

    def test_sum_of_causal_scores_matches_whole_list(self):
        self.assertEqual(len(rules.COMBOS),1820)
        self.assertEqual(len(set(map(tuple,rules.COMBOS.tolist()))),1820)
        gen=t.Generator().manual_seed(9402)
        draw=lambda *shape:t.randn(*shape,dtype=t.double,generator=gen)
        x,v=draw(32,16,7),draw(32,16,4)
        beta=draw(15,3)
        ids=t.randint(1820,(32,),generator=gen)
        m=rules.SETS[ids]
        exact=rules.set_parts(x,v,m.unsqueeze(0))@beta
        observed=t.zeros_like(exact)
        past=t.zeros(4,dtype=t.double)
        for j in range(32):
            observed+=rules.all_scores(x[j],v[j],past,beta)[ids[j]]/32
            past=rules.DECAY*past+(1-rules.DECAY)*(m[j]@v[j])/4
        t.testing.assert_close(observed,exact,rtol=1.e-11,atol=1.e-12)

    def test_guard(self):
        point=t.zeros(16,1,dtype=t.double)
        point[5:9]=1
        latent=t.zeros(16,1,dtype=t.double)
        fallback=rules.SETS[0].bool()
        disagree=t.tensor([[1.,-1.]],dtype=t.double)
        m,_,back=rules.select(point,latent,disagree,alternative=fallback)
        self.assertTrue(back and t.equal(m,fallback))
        m,_,back=rules.select(point,latent,disagree.abs(),alternative=fallback)
        self.assertFalse(back)
        self.assertEqual(t.where(m)[0].tolist(),[5,6,7,8])

    def test_order_labels(self):
        costs=t.tensor([1.,2.,3.,4.])
        gains=fit.signed_gains(costs,costs.flip(0))
        self.assertLess(float(gains[0]),0)
        self.assertEqual(float(gains[1]),0)
        self.assertEqual(float(gains[2]),0)


if __name__=="__main__":
    unittest.main()
