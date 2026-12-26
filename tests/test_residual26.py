import importlib.util
import unittest
from pathlib import Path
from unittest.mock import patch

from robofidelity import residual26 as budget
from tools import rf_residual26 as study


class Residual(unittest.TestCase):
    def test_instrumentation(self):
        code=budget.generate()
        self.assertIn("apparent_gap(M,grad,scale)",code["go2_fast.h"])
        self.assertIn("apparent_gap(M,grad,scale)",code["warp23.cu"])
        self.assertEqual(code["guard26.cu"].count("cap_gap>j.accept"),2)
        self.assertEqual(code["guard26.cu"].count("sub==10?j.tolerance:j.low_tol"),2)
        self.assertEqual(code["go2_fast.h"].count("out.failure=1"),5)
        self.assertEqual(budget.CASES["strict"],(30,1e-8,1e-8,-1.))
        self.assertEqual(budget.CASES["stop"][:3],budget.CASES["strict"][:3])
        self.assertTrue(all(k[0] in (30,60) for k in budget.CASES.values()))

    def test_counterbalance(self):
        stub={f"guard-{code}":dict(kind="guard",needs=["compile"]) for code in (4,10)}
        for b in (1,2):
            for code in (4,10):
                stub[f"r{b}-event-{code}"]=dict(kind="closed",block=b,dt=code/10)
        with patch.object(study,"sha",return_value=study.ORIGINAL), \
             patch.object(study,"read",return_value=dict(plan=study.ORIGINAL,jobs=stub)):
            rows=study.jobs(Path("."))
        self.assertEqual(len(rows),35)
        q=[[(a["setting"],a["dt"]) for a in rows.values() if a.get("block")==b] for b in (1,2)]
        self.assertEqual(q[0],q[1][::-1])

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"numpy")
    def test_energy_inequality(self):
        import numpy as np
        gen=np.random.default_rng(260026)
        for _ in range(40):
            b=gen.normal(size=(18,18))
            m=b.T@b+np.eye(18)
            j=gen.normal(size=(8,18))
            h=m+j.T@j
            d=gen.normal(size=18)
            g=h@d
            bound=g@np.linalg.solve(m,g)
            self.assertLessEqual(d@m@d,d@h@d+1e-9)
            self.assertLessEqual(d@h@d,bound+1e-9)
