import itertools
from pathlib import Path
import unittest

from tools import rf_forecast02 as f

try:
    import numpy as np
except ImportError:
    np=None


class ForecastSignal(unittest.TestCase):
    @unittest.skipIf(np is None,"optional NumPy")
    def test_risk_identity(self):
        rng=np.random.default_rng(501)
        x=rng.normal(size=(8,4,2))
        p,_,_,_=f.forecast(x)
        modified=x.copy()
        modified[-1]*=50.
        np.testing.assert_equal(p,f.forecast(modified)[0])
        row=f.sufficient(x)[0]["all"]
        for a in (0.,.2,1.):
            direct=(np.square(x)-np.square(x-a*p))[4:].sum()
            self.assertAlmostEqual(f.improvement(row,a),direct)

    @unittest.skipIf(np is None,"optional NumPy")
    def test_exact_sign_expectation(self):
        y=np.random.default_rng(123).normal(size=(7,4,3))
        rows=f.sufficient(y)[0]["all"]
        differences=[]
        for signs in itertools.product((-1,1),repeat=len(y)):
            x=y*np.array(signs)[:,None,None]
            p=f.forecast(x)[0]
            differences.append(np.square(x[4:]-p[4:]).sum())
        self.assertAlmostEqual(np.mean(differences),rows["y2"]+rows["null_p2"])

    def test_frozen_shrinkage(self):
        self.assertEqual(f.scale([dict(p2=0.,py=0.,pc2=0.,pcy=0.)]),dict(raw=0.,centered=0.))
        self.assertEqual(f.scale([dict(p2=1.,py=2.,pc2=3.,pcy=-1.)]),dict(raw=1.,centered=0.))
        root=Path(__file__).resolve().parents[1]/"data/review02"
        d=f.read(root/"first-signal-0.json")
        for robot,y in d.items():
            p=y["proxy"]
            self.assertEqual((p["robot"],p["arm"],p["block"]),(robot,"random",0))
            self.assertEqual(len(p["by_id"]),12)
            self.assertEqual(f.scale([v["all"] for v in p["by_id"].values()]),p["fit"])
            self.assertEqual(p["results"]["all"]["unshrunk"]["identities_helped"],0)
            self.assertEqual(set(y["behavior"]["seeds"]),set(map(int,p["by_id"])))
            for m,v in y["behavior"]["totals"].items():
                self.assertEqual(sum(u[0] for u in v["strata"]),2304)
                self.assertEqual(sum(u[1] for u in v["strata"]),v["success"])
                self.assertEqual(sum(u[2] for u in v["strata"]),v["unsafe"])
            q=f.read(root/"first-signal-1.json")[robot]["proxy"]
            self.assertEqual(q["block"],1)
            self.assertEqual(q["fit"],p["fit"])
            self.assertEqual(q["source_plan"],p["source_plan"])
            self.assertTrue(set(q["by_id"]).isdisjoint(p["by_id"]))
            self.assertEqual(sorted(map(int,q["by_id"])),list(f.first.SEEDS[12:]))
            self.assertEqual(q["results"]["all"]["unshrunk"]["identities_helped"],0)
            for k in ("all","128","256","384","512"):
                rows=[v[k] for v in q["by_id"].values()]
                for arm,coef,within in (("unshrunk",1.,False),("within",1.,True),
                                        ("scaled",p["fit"]["raw"],False),
                                        ("scaled_within",p["fit"]["centered"],True)):
                    delta=sum(f.improvement(row,coef,within) for row in rows)
                    denom=sum(row["yc2" if within else "y2"] for row in rows)
                    self.assertAlmostEqual(q["results"][k][arm]["ratio_to_zero_error"],1.-delta/denom)
