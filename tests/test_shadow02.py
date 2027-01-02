from __future__ import annotations
import itertools
import unittest

from robofidelity import shadow02 as s
from tools import rf_shadow02 as study
try:
    import numpy as np
except ImportError:
    np=None


class ShadowTest(unittest.TestCase):
    @unittest.skipIf(np is None,"optional NumPy")
    def test_all_finite_partitions(self):
        # One high probe and three low probes. Enumerate every disjoint assignment.
        x=np.arange(8)
        groups=x//2
        fine=np.stack((2*x+1,(x-3)**2),axis=1).astype(float)
        for low in (fine.copy(),-fine.copy(),np.stack((x%3,x+4),axis=1)):
            y=[]
            z=[]
            for i in x:
                for low_ids in itertools.combinations(x[x!=i],3):
                    idx=np.array([i])
                    y.append(s.difference(groups,idx,fine[idx],low[idx]))
                    actual=low.copy()
                    actual[i]=fine[i]
                    z.append(s.credit02.contrast(actual,groups,idx,np.array(low_ids)))
            theory=s.variance(groups,fine,low,1,3)
            np.testing.assert_allclose(np.mean(y,0),np.mean(z,0),atol=1.e-10)
            self.assertAlmostEqual(theory["target_energy"],float(np.square(np.mean(y,0)).sum()))
            self.assertAlmostEqual(theory["paired"],float(np.var(y,axis=0).sum()))
            self.assertAlmostEqual(theory["independent"],float(np.var(z,axis=0).sum()))
            if np.array_equal(low,-fine):
                self.assertGreater(theory["paired"],theory["independent"])

    def test_graph_and_cost(self):
        tasks=study.design()
        self.assertEqual(len(tasks),295)
        self.assertEqual(sum(q["kind"]=="train" for q in tasks.values()),240)
        self.assertEqual(sum(q["kind"]=="pair" for q in tasks.values()),48)
        for q in tasks.values():
            self.assertTrue(q["cpu"])
            if q["kind"]=="train":
                self.assertEqual(q["panels"],list(study.full.SCENES))
                self.assertIn(q["seed"],study.full.SEEDS)
                self.assertEqual(q["updates"],512)
                self.assertEqual(q["needs"],["check-"+q["robot"]])
        self.assertEqual(4*2*10*512,40960)
        self.assertAlmostEqual(40960/3276800,.0125)
        self.assertEqual(4*4*16*30,7680)

    def test_criteria_do_not_accept_changed_random_path(self):
        a=dict(requests="a",initial="b",progress="c",points={"512":{"identity":"d"}})
        self.assertTrue(study.identical(a,a))
        self.assertFalse(study.identical(a,dict(a,requests="x")))
        self.assertFalse(study.identical(a,dict(a,points={"512":{"identity":"y"}})))
