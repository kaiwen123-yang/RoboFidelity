"""Prevent using the same suffix as a selection rule and as its own test."""
import importlib.util
import json
from pathlib import Path
import unittest

from robofidelity import forecast27 as f


class Forecast(unittest.TestCase):
    def test_evidence_identity(self):
        path=Path(__file__).resolve().parents[1]/"data"
        q=json.loads((path/"review27/forecast.json").read_bytes())
        stamp=json.loads((path/"review26/exchange26.json").read_bytes())
        self.assertEqual(q["inputs"]["plan"],stamp["plan"])
        self.assertEqual(len(q["rows"]),18)
        for row in q["rows"].values():
            self.assertEqual(len(row["per_id"]),16)
            self.assertLess(row["fit_max_abs_error"],1e-7)
            d=row["mean"]
            self.assertEqual(d["random"],d["k"]/d["n"])
            self.assertEqual(d["in_sample"],sorted(d["in_sample"],reverse=True))
            self.assertLessEqual(max(d["selected"].values()),d["in_sample"][-1])
            self.assertEqual(len(d["cross"]),3)
        m=q["rows"]["448-10-128"]["mean"]
        self.assertAlmostEqual(m["selected"]["energy"],.351245,places=6)
        self.assertAlmostEqual(m["cross"][-1],.349931,places=6)
        self.assertAlmostEqual(m["in_sample"][0],.860143,places=6)

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"NumPy is used in source-data verification")
    def test_cross_future_and_variance(self):
        import numpy as np
        import itertools
        z=np.array([[1.,0],[0.,1.]])
        r=f.repeated(z,1,{"always":np.array([1.,0.])})
        self.assertEqual(r["in_sample"],[1.,.5])
        self.assertEqual(r["cross"],[0.])
        self.assertAlmostEqual(r["repeatable_energy"],-.5)
        self.assertAlmostEqual(r["marginal_energy"],.5)
        scenarios=np.array([[.7,.2,.1],[.1,.3,.6]],float)
        attrs=[f.repeated(scenarios[list(v)],1) for v in itertools.product(range(2),repeat=4)]
        avg=f.mean(attrs)
        mu=scenarios.mean(0)
        self.assertAlmostEqual(avg["repeatable_energy"],sum((mu-1/3)**2))
        self.assertLessEqual(max(avg["cross"]),mu.max()+1e-12)
        self.assertGreaterEqual(min(avg["in_sample"]),mu.max()-1e-12)
        self.assertGreaterEqual(avg["plugin_l2_ceiling"],mu.max())
        self.assertEqual(f.hit(np.array([.3,.7]),np.array([5,5]),1),.3)
        for bad in [np.zeros((3,5)),np.array([[1,-1],[0,0]]),np.ones((1,5)),np.full((2,4),np.nan)]:
            with self.assertRaises(ValueError):
                f.shares(bad)
