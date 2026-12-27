import unittest
from collections import Counter
from tools import rf_readout27 as r, rf_batch26 as batch


class Readout(unittest.TestCase):
    def test_plan_and_reference_direction(self):
        jobs = r.design()
        self.assertEqual(Counter(x["kind"] for x in jobs.values()),
                         dict(build=1, test=2, handoff=1, physical=72, train=240, screen=240, control=48))
        self.assertEqual(r.SUBS, (40,20,10,5,2))
        self.assertFalse(set(r.PILOT) & set(r.h.TEST))
        self.assertEqual(jobs["handoff"]["hold"][-1],r.NATIVE)
        seen = set()
        for k, j in jobs.items():
            self.assertTrue(set(j.get("needs",[])) <= seen)
            seen.add(k)
            self.assertEqual(batch.task(k, j)["lane"],"cpu")
            if j["kind"] in ("train","physical"):
                self.assertEqual(j["needs"],["handoff"])
                self.assertIn(j["seed"],r.h.TEST)
            if j["kind"] == "control":
                self.assertEqual({jobs[p]["label"] for p in j["needs"]}, set(r.MODES))
                for p in j["needs"]:
                    t, = jobs[p]["needs"]
                    q = jobs[t]
                    self.assertEqual((q["age"], q["updates"], q["order"], q["seed"]),
                                     (448, 20, j["order"], j["seed"]))
                    self.assertEqual((q["arm"],q["dt"],q["mean"]),r.MODES[jobs[p]["label"]])

    def test_same_2ms_integral_for_constant_force(self):
        for sub in r.SUBS:
            for force in (0., 10., 200., -5.):
                self.assertAlmostEqual(sum(force*.002/sub for _ in range(sub))/.002,force)
        self.assertEqual(sum([0.,80.,0.,0.])*.0005/.002,20.)
