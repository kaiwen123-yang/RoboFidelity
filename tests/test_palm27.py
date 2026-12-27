from collections import Counter
from importlib.util import find_spec
import unittest

from tools import rf_palm27 as p, rf_batch26 as batch


class Palm(unittest.TestCase):
    def test_rosters_and_budget(self):
        design = p.design()
        self.assertEqual(Counter(x["kind"] for x in design.values()),
                         dict(basis=1, pilot=36, select=4, train=8, compare=8, step=2))
        seen, pilots, full = set(), set(), set()
        for k, row in design.items():
            self.assertTrue(set(row.get("needs", [])+row.get("after", [])) <= seen)
            seen.add(k)
            if row["kind"] == "pilot":
                mode = row["mode"]
                waves = p.layout(mode, row["seeds"])
                self.assertEqual([s for wave in waves for keys in wave for s in keys], row["seeds"])
                pilots.update(row["seeds"])
                self.assertEqual(row["updates"], 16)
            if row["kind"] == "train":
                full.update(row["seeds"])
                self.assertEqual(row["panels"], list(p.prior.PANELS))
                self.assertEqual(row["points"], list(p.prior.POINTS))
                self.assertEqual(row["updates"], 512)
            if row["kind"] in ("pilot", "train"):
                self.assertEqual(row["ms"], 2)
                self.assertTrue(batch.task(k, row)["alone"])
        self.assertFalse(full & pilots)
        self.assertEqual((len(pilots), len(full)), (12, 12))
        self.assertEqual(p.layout("pool4g", list(range(6))), [[[0, 1, 2, 3]], [[4, 5]]])
        self.assertEqual(p.layout("swap4", list(range(6))), p.layout("swap4g", list(range(6))))

    def test_qualify_against_matched_capacity(self):
        table = {mode: [dict(block=i, first=None, steady=2.) for i in (1, 2)] for mode in p.MODES}
        for mode, tm in (("solo6", 1.9), ("pool6", 1.), ("pool4g", 1.5), ("swap4g", 1.4)):
            for row in table[mode]:
                row["steady"] = tm
        modes, run = p.choose(table)
        self.assertEqual(modes["capped"], "pool4g")
        self.assertTrue(all(run.values()))
        table["swap4g"][1]["steady"] = 1.46
        self.assertFalse(p.choose(table)[1]["dynamic"])
        table["swap4g"][1]["steady"] = 1.4
        table["pool6"][0]["first"] = (3, "s", "adam")
        modes, run = p.choose(table)
        self.assertEqual(modes["shared"], modes["capped"])
        self.assertTrue(run["shared"] and not run["capped"])
        table["swap4g"].pop()
        self.assertFalse(p.choose(table)[1]["dynamic"])

    @unittest.skipUnless(find_spec("torch") and find_spec("mujoco"), "D54 native CPU")
    def test_uncaptured_gradient_matches_original_including_restore(self):
        from robofidelity import handgraph27 as graph, handshare26 as hand
        h, t = hand.h, hand.t
        t.set_num_threads(1)
        dev = t.device("cpu")
        s = 2703997
        scene = hand.ActiveScene(h.Native(8, 2), "spin", s, True)
        a, b = h.Agent(dev, s), graph.Agent(dev, s)
        for i in range(4):
            roll = a.collect(scene)
            b.gen.set_state(a.gen.get_state())
            self.assertEqual(a.update(roll), b.update(roll))
            self.assertEqual(h.digest(a.actor.state_dict()), h.digest(b.actor.state_dict()))
            self.assertEqual(h.digest(a.critic.state_dict()), h.digest(b.critic.state_dict()))
            self.assertTrue(t.equal(a.gen.get_state(), b.gen.get_state()))
            for x, y in zip(a.params, b.params, strict=True):
                self.assertEqual(h.digest(a.opt.state[x]), h.digest(b.opt.state[y]))
            if i == 1:
                backup = b.snapshot()
                b = graph.Agent(dev, s)
                b.actor.load_state_dict(backup["actor"])
                b.critic.load_state_dict(backup["critic"])
                b.opt.load_state_dict(backup["optimizer"])
                b.gen.set_state(backup["rng"])
                b.updates = backup["updates"]
