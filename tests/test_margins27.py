"""Invariance, integrated error and development evidence for choosing how many worlds to protect."""
import importlib.util
import json
import unittest

from tools import rf_margins27 as m


class Evidence(unittest.TestCase):
    def test_marginal_risk_split_and_reference(self):
        folder = m.ROOT/"data/review27"
        validation = json.loads((folder/"native-results.json").read_bytes())["validation"]
        d = json.loads((folder/"margins.json").read_bytes())
        self.assertEqual(d["mode"], "native")
        self.assertTrue(set(d["training"]).isdisjoint(d["validation"]))
        self.assertEqual((len(d["training"]),len(d["validation"])), (16,8))
        self.assertEqual(d["inputs"][0]["plan"], json.loads((folder/"history27.json").read_bytes())["plan"])
        for age, item in d["ages"].items():
            q = item["native"]
            self.assertEqual(q["quota"], [64,128,256])
            self.assertAlmostEqual(q["observed"][1], validation[age]["energy"]["energy"]["candidate"])
            self.assertEqual(q["ranks_per_parent"], 12)
            self.assertEqual(len(q["windows"]), 12)
            for key, p in q["methods"].items():
                self.assertEqual(len(p["per_parent"]), 8)
                self.assertAlmostEqual(sum(p["per_parent"])/8, sum(p["marginal_loss"])/2)
                self.assertAlmostEqual(p["paired_vs_original"]["candidate"], sum(p["per_parent"])/8)
                for i in range(3):
                    self.assertAlmostEqual(sum(w[key][i] for w in q["windows"])/12, p["predicted"][i])
                self.assertTrue(0 <= min(p["predicted"]) <= max(p["predicted"]) <= 1)
            self.assertTrue(0 <= item["calibration"]["weight"] <= 1)
        mid = d["ages"]["256"]["native"]
        self.assertGreater(mid["windows"][0]["original"][1], .98)
        self.assertLess(mid["windows"][0]["observed"][1], .25)
        self.assertLess(mid["methods"]["shrink"]["mae"][1], .06)
        late = d["ages"]["448"]["native"]["methods"]
        self.assertGreater(late["center"]["mae"][1], late["original"]["mae"][1])


@unittest.skipUnless(importlib.util.find_spec("numpy"), "numerical properties require NumPy")
class Prices(unittest.TestCase):
    def test_counterexample_at_equal_ranking(self):
        import numpy as np
        s = np.tile(np.r_[np.ones(128), np.zeros(384)], (2,1))
        s[1] += 2
        y = np.ones_like(s)/512
        fixed, levels = m.rules(s, y, dict(weight=.53, frozen_curve=[.15,.27,.53]))
        choices = [m.rule.maximize(row, [1.,1.125,1.375], 1.3) for row in levels["original"]]
        self.assertEqual(choices, [1,0])
        self.assertTrue(np.array_equal(fixed[0],fixed[1]))
        for k in ("center","project","shrink","constant","uniform"):
            self.assertTrue(np.allclose(levels[k][0],levels[k][1], atol=1e-13))

    def test_projection_conditions(self):
        import numpy as np
        rng = np.random.default_rng(27)
        x = 3*rng.normal(size=(32, 512))
        p = m.projection(x)
        self.assertTrue(np.allclose(p.sum(1), 512))
        self.assertTrue(np.all(p >= 0))
        self.assertTrue(np.allclose(p, m.projection(x+np.arange(32)[:,None])))
        self.assertTrue(np.allclose(p, m.projection(p)))
        for a, b in zip(x, p, strict=True):
            shift = a[b>0]-b[b>0]
            self.assertTrue(np.allclose(shift, shift[0]))
            self.assertTrue((a[b==0] <= shift[0]).all())
        self.assertTrue(np.array_equal(m.projection(np.zeros((2,5))),np.ones((2,5))))

    def test_price_integral_independent_calculation(self):
        import numpy as np
        p = (np.arange(10000)+.5)/10000
        observed = np.array([[.125,.27,.52], [.2,.39,.59]])
        estimated = np.array([[.15,.4,.8], [.1,.11,.19]])
        area = m.marginal_risk(estimated, observed)
        for i in range(len(observed)):
            for j in (0,1):
                actual = np.diff(observed[i])[j]
                proposed = np.diff(estimated[i])[j]
                direct = np.maximum(0.,actual-p)-(proposed > p)*(actual-p)
                self.assertAlmostEqual(area[i,j],float(direct.mean()),places=13)
        with self.assertRaises(ValueError):
            m.marginal_risk(estimated,observed[:,::-1])
