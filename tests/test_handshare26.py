import copy
import importlib.util
import math
from pathlib import Path
import tempfile
import unittest

from tools import rf_handshare26 as r


class HandShare(unittest.TestCase):
    def test_layout_and_fresh_identities(self):
        d = r.design()
        self.assertEqual(len(d), 30)
        seen, early, late = set(), set(), set()
        for key, x in d.items():
            self.assertTrue(set(x.get("needs", [])+x.get("after", [])) <= seen)
            seen.add(key)
            if x["kind"] == "probe":
                schedule = r.layout(x["mode"], x["seeds"])
                self.assertEqual([k for wave in schedule for worker in wave for k in worker], x["seeds"])
                early.update(x["seeds"])
            if x["kind"] == "full":
                late.update(x["seeds"])
                self.assertEqual((x["ms"], x["updates"], x["panels"]), (5, 512, list(r.PANELS)))
        self.assertFalse(early & late)
        self.assertEqual((len(early), len(late)), (12, 12))
        self.assertEqual([q["arm"] for q in d.values() if q["kind"] == "full"],
                         [*r.ARMS, *reversed(r.ARMS)])
        self.assertEqual(len(r.layout("solo6", list(range(6)))[0]), 6)
        self.assertEqual(len(r.layout("pool6", list(range(6)))[0]), 1)
        with self.assertRaises(ValueError):
            r.layout("pool6", [0]*6)

    def test_no_speed_credit_for_unverified_arms(self):
        q = {k: [dict(first=None, steady=2.), dict(first=None, steady=2.)] for k in r.MODES}
        q["pool2"][0]["first"] = (3, "a", "rng")
        q["pool3"].pop()
        self.assertEqual(r.choose("shared", q), "pool6")
        q["pool6"][1]["first"] = (1, "b", "plant")
        self.assertIsNone(r.choose("shared", q))
        q["solo2"][0]["steady"] = 1.
        self.assertEqual(r.choose("independent", q), "solo2")
        self.assertFalse(r.release_full("dynamic", q)[0])
        q["swap4"] = [dict(first=None, steady=.95), dict(first=None, steady=1.93)]
        self.assertTrue(r.release_full("dynamic", q)[0])
        q["swap4"][1]["steady"] = 1.94
        self.assertFalse(r.release_full("dynamic", q)[0])

    def test_two_exam_panels_and_consecutive(self):
        rows = [dict(n=32, scenario=n, judge_ms=1., control_ms=50, task="spin", commands=100,
                     success=k, drop=0, limit=0) for k, n in zip((30, 26), r.PANELS)]
        self.assertTrue(r.qualified(rows))
        for i, key, v in [(0, "success", 29), (1, "success", 25), (0, "drop", 2), (0, "limit", 1)]:
            y = copy.deepcopy(rows)
            y[i][key] = v
            self.assertFalse(r.qualified(y))
        record = {str(u): dict(qualified=u in (128, 384, 512), clock=u*2) for u in r.POINTS}
        self.assertIsNone(r.passing(record))
        record["448"]["qualified"] = True
        self.assertEqual(r.passing(record), 896)
        entry = dict(success=32, drop=0, limit=0, per_case=dict(
            drop=[False]*32, limited=[False]*32, hold=[10]*32, support_yaw=[math.pi]*32,
            tip_changes=[2]*32, qualified=[True]*32))
        r.validate_panel(entry)
        entry["per_case"]["tip_changes"][3] = 1
        with self.assertRaises(ValueError):
            r.validate_panel(entry)

    def test_first_difference_and_missing_coverage(self):
        step = {k: k for k in ("model", "adam", "rng", "task", "plant", "trajectory")}
        bank = {str(i): dict(initial="s", progress=[1, 2, 3], evidence={"1": step.copy()},
                             saved={"3": dict(actor="a")}, warnings={}) for i in range(6)}
        other = copy.deepcopy(bank)
        self.assertIsNone(r.identity(bank, other)["first"])
        other["5"]["evidence"]["1"]["plant"] = "wrong"
        other["4"]["saved"]["3"]["actor"] = "new"
        self.assertEqual(r.identity(bank, other)["first"], (1, "5", "plant"))
        del other["0"]
        with self.assertRaises(ValueError):
            r.identity(bank, other)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("mujoco"), "D54 native")
    def test_separate_and_vectorized_rollouts(self):
        from robofidelity import handshare26 as p
        h, t = p.h, p.t
        t.set_num_threads(1)
        world, ids = 8, [2699900, 2699901, 2699902]
        cpu = t.device("cpu")
        original = [p.ActiveScene(h.Native(world, 5), "spin", s, True) for s in ids]
        nets = [h.Agent(cpu, s) for s in ids]
        scene = p.SharedScene(h.Native(world*len(ids), 5), ids, world)
        agents = [h.Agent(cpu, s) for s in ids]
        for _ in range(5):
            baseline = [a.collect(b) for a, b in zip(nets, original)]
            joint = p.collect(scene, agents, world)
            for i, (x, y) in enumerate(zip(baseline, joint)):
                self.assertTrue(all(t.equal(a, b) for a, b in zip(x, y, strict=True)))
                for k in p.TASK_STATE:
                    self.assertTrue(t.equal(getattr(original[i], k), getattr(scene, k)[world*i:world*(i+1)]))
                self.assertEqual(nets[i].update(x), agents[i].update(y))
                self.assertEqual(h.digest(nets[i].actor.state_dict()), h.digest(agents[i].actor.state_dict()))
        self.assertGreater(int(scene.episode.max()), 0)
        # The following tests serialization only. It does not claim to have moved a native MjData.
        for k in p.PLANT_STATE:
            if not hasattr(scene.p, k):
                setattr(scene.p, k, t.arange(scene.n))
        before = p.traces(agents[0], scene, 0, joint[0], world)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)/"state.pt"
            t.save(p.pause(agents[0], scene, 0, ids[0], world), out)
            restored = t.load(out, map_location="cpu", weights_only=True)
            new = h.Agent(cpu, ids[0])
            p.restore(new, scene, 2, ids[0], restored, world)
            self.assertEqual(before, p.traces(new, scene, 2, joint[0], world))
            with self.assertRaises(ValueError):
                p.restore(new, scene, 1, ids[1], restored, world)


if __name__ == "__main__":
    unittest.main()
