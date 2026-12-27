import unittest
from collections import Counter
from importlib.util import find_spec
from tools import rf_grip27 as run, rf_batch26 as batch
from robofidelity import grip27 as g


class HandTransfer(unittest.TestCase):
    def test_parents_and_reference(self):
        d = run.design()
        self.assertEqual(Counter(j["kind"] for j in d.values()),
                         dict(check=1, release=1, label=36, fit=6, test=36, train=216, judge=216, compare=24))
        seen = set()
        self.assertTrue(set(run.BLOCKS[1]).isdisjoint(run.BLOCKS[2]))
        for key,j in d.items():
            self.assertEqual(batch.task(key,j)["lane"], "cpu")
            self.assertTrue(set(j.get("needs",())) <= seen)
            seen.add(key)
            if j["kind"] == "fit":
                self.assertEqual([d[x]["seed"] for x in j["needs"]], run.BLOCKS[3-j["group"]])
            if j["kind"] == "train":
                self.assertEqual((j["age"], j["updates"]), (448,16))
                if j["arm"] in g.COLUMNS:
                    fit = d[j["needs"][0]]
                    self.assertNotIn(j["seed"], [d[k]["seed"] for k in fit["needs"]])
            if j["kind"] == "compare":
                self.assertEqual(set(d[x]["arm"] for x in j["needs"]), set(run.ARMS))
                self.assertTrue(all((d[x]["seed"],d[x]["order"]) == (j["seed"],j["order"]) for x in j["needs"]))

    @unittest.skipUnless(find_spec("torch") and find_spec("numpy"), "D54 CPU")
    def test_mixed_counts_and_sign(self):
        import torch as t
        t.set_num_threads(1)
        n = 1024
        pick = g.private_mask(t.zeros(n), n//4)
        self.assertTrue(pick[:256].all() and not pick[256:].any())
        for name in run.ARMS[3:]:
            m = run.plan(name, n, pick)
            self.assertEqual(int((m == 2).sum()), 8192)
            self.assertEqual(int((50//m).sum()), 450560)
        x = t.randn(2, 128, len(g.FEATURES), generator=t.Generator().manual_seed(6))
        y = t.stack((t.ones_like(x[:,:,0]), -x[:,:,0]), dim=-1)
        fit = g.fit(x,y)
        self.assertEqual(set(fit["outputs"]), {"risk","benefit"})
        rank = g.rank(x[0], fit)
        self.assertLess(float(x[0,g.private_mask(rank[:,1],32),0].mean()), 0.)
        self.assertTrue(t.isfinite(rank).all())

    @unittest.skipUnless(find_spec("torch") and find_spec("mujoco"), "D54 CPU")
    def test_real_native_subset(self):
        self.assertTrue(run.trial()["mixed"])
