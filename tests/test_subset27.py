"""The fixed-size linear projection can be checked without any robot data."""
from importlib.util import find_spec
import unittest

from robofidelity import transfer27 as tr
from tools import rf_subset27 as audit


@unittest.skipUnless(find_spec("numpy"),"projection property checks require NumPy")
class Projection(unittest.TestCase):
    def test_exact_additive_and_constant(self):
        import numpy as np
        m=tr.subsets(8,3)
        for coef in (np.zeros(8),np.arange(8,dtype=float),np.array([1.,-2.,-2.,0.,.2,.4,.6,.8])):
            values=m@coef+10
            projected,y=audit.additive(m,values)
            self.assertTrue(np.allclose(values,projected,atol=1e-12))
            self.assertTrue(np.allclose((coef-coef.mean()),-7*y/8,atol=1e-12))

    def test_compare_full_least_squares(self):
        import numpy as np
        rng=np.random.default_rng(28)
        for n in (4,8,12):
            for k in (1,2,n-1):
                m=tr.subsets(n,k)
                values=rng.normal(size=len(m))
                expected=m@np.linalg.lstsq(m,values,rcond=None)[0]
                fit,y=audit.additive(m,values)
                self.assertTrue(np.allclose(fit,expected,atol=1e-12))
                rank=np.argsort(-y,kind="stable")
                chosen,=np.flatnonzero(m[:,rank[:k]].sum(1)==k)
                self.assertAlmostEqual(fit[chosen],fit.min())
                self.assertLessEqual(values[chosen]-values.min(),2*np.abs(values-fit).max()+1e-12)
        with self.assertRaises(ValueError):
            audit.additive(m[:-1],values[:-1])

    def test_label_diagnostics(self):
        import numpy as np
        rng=np.random.default_rng(230)
        a,b=rng.normal(size=(2,2,16,3))
        z,_,_,_,g=tr.label(a,b,mini=4)
        scores=dict.fromkeys(("exchange","energy","mechanical","reverse","random"),float(g.mean()))
        scores["post"]=float(g.min())
        s=audit.window(g,z,scores)
        self.assertAlmostEqual(s["linear_gap"]+s["predicted_gap"],s["exchange"]-s["best"])
        self.assertLessEqual(s["linear_gap"],s["bound"]+1e-12)
        self.assertAlmostEqual(s["exchange"],1.)
        self.assertGreaterEqual(s["explained"],0.)
        z[0,1]+=.2
        with self.assertRaises(ValueError):
            audit.window(g,z,scores)

class TrainingEvidence(unittest.TestCase):
    def test_paired_panels(self):
        import json
        folder=audit.ROOT/"data/review27"
        def load(name):
            return json.loads((folder/(name+".json")).read_bytes())
        q=load("cross-training")
        z=load("subset")
        self.assertEqual(q["source"],"transfer27")
        self.assertEqual(q["receipt_sha256"],z["source_receipt"])
        self.assertEqual(q["inputs"],z["signature"])
        self.assertEqual(q["verified_ledger"]["plan"],load("transfer27")["plan"])
        self.assertEqual(q["verified_ledger"]["members"],q["members_sha256"])
        self.assertEqual(q["inputs"]["states"],{"done":309})
        self.assertEqual(q["tiny_report_float_differences"],0)
        self.assertTrue(q["report"]["eligible"])
        self.assertEqual(q["audit"]["counts"],dict(runs=168,actions=44040192,iterations=86016,
                                                    microsteps=550502400,fine=11010048))
        for robot,data in q["report"]["results"].items():
            self.assertEqual(set(data["scores"]),{"previous","additional"})
            self.assertEqual(len(data["costs"]),7)
            for table in data["scores"].values():
                self.assertEqual(len(table),11 if robot=="g1" else 10)
                for arm,d in table.items():
                    self.assertEqual(sum(v[0] for v in d["bins"]),d["cases"])
                    self.assertEqual(d["cases"],1152)
                    self.assertEqual(sum(v[1] for v in d["bins"]),d["success"])
                    self.assertEqual(sum(v[2] for v in d["bins"]),d["unsafe"])
                    self.assertEqual(sum(d["timing"]),d["unsafe"])
                    self.assertEqual(len(d["per_id"]),12)
                    for ref,c in d["comparisons"].items():
                        self.assertEqual(d["success"]-table[ref]["success"],c["gained"]-c["lost"])
                        self.assertEqual(c["success"]["identities"],12)
                        self.assertAlmostEqual(c["unsafe"]["estimate"],(d["unsafe"]-table[ref]["unsafe"])*100/1152)
            for arm, contrast in z["panel_shift_vs_control"][robot].items():
                replay=audit.composition(data["scores"],arm)
                self.assertEqual(contrast.keys(),replay.keys())
                for k in contrast:
                    self.assertAlmostEqual(contrast[k],replay[k],places=12)
            self.assertEqual(set(z["rows"][robot]),{"64","256","448"})
            for value in z["rows"][robot].values():
                self.assertEqual(len(value["by_id"]),12)
                avg=value["mean"]
                self.assertAlmostEqual(avg["linear_gap"]+avg["predicted_gap"],avg["exchange"]-avg["best"])
                self.assertLessEqual(avg["linear_gap"],avg["bound"])
        self.assertEqual(q["report"]["results"]["g1"]["scores"]["additional"]["ankle"]["success"],756)
        self.assertEqual(q["report"]["results"]["panda"]["scores"]["previous"]["random"]["success"],602)
