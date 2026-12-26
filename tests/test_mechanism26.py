import unittest
from tools import rf_mechanism26 as m

class Mechanism(unittest.TestCase):
    def test_groups(self):
        keys=[v for group in m.GROUPS for v in group]
        self.assertEqual(set(keys),{"x","a","lp","done","adv","value","label"})
        self.assertEqual(len(keys),len(set(keys)))
        a={k:1 for k in keys}
        b={k:2 for k in keys}
        self.assertEqual(m.substitute(a,b,7),b)
        self.assertEqual(m.substitute(a,b,0),a)
        self.assertEqual(m.substitute(a,b,4),dict(a,label=2))

    def test_joint_effects(self):
        errors={mask:(0 if mask&1 else 2)+(0 if mask&2 else 4)+(0 if mask&4 else 1) for mask in range(8)}
        for x,y in zip(m.shapley(errors),(2.,4.,1.),strict=True):
            self.assertAlmostEqual(x,y)
        errors[3]=8
        self.assertAlmostEqual(sum(m.shapley(errors)),errors[0]-errors[7])
        with self.assertRaises(ValueError):
            m.shapley({0:1.,7:0.})

    def test_local_vs_rolling(self):
        from tools.rf_pool import read
        from pathlib import Path
        d=read(Path(__file__).resolve().parents[1]/"data/review26/pulse-results.json")["table"]
        self.assertEqual(sum(r["events"] for r in d.values()),3596)
        self.assertTrue(all(r["events"]==r["methods"]["event"]["covered"] for r in d.values()))
        self.assertTrue(all(r["methods"]["event"]["rollout_flips"]>0 for r in d.values()))
