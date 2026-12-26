import copy
import importlib.util
import unittest
from collections import Counter
from types import SimpleNamespace

from tools import rf_relay26 as r, rf_batch26
from robofidelity import relay26


class Relay(unittest.TestCase):
    def test_schedule(self):
        plans = {k: r.intervals(r.IDS, k, 64) for k in ("dynamic", "waves")}
        self.assertEqual([len(s) for s, _ in plans["waves"]], [16, 8])
        self.assertEqual([len(s) for s, _ in plans["dynamic"]], [16, 16, 16])
        for p in plans.values():
            self.assertEqual(sum(len(s)*n for s, n in p), 24*64)
            for s in r.IDS:
                self.assertEqual(sum(names.count(s)*n for names, n in p), 64)
        a, b, c = [set(s) for s, n in plans["dynamic"]]
        self.assertEqual(len(a & b & c), 0)
        self.assertEqual([len(x) for x in (a & b, b & c, a & c)], [8]*3)
        with self.assertRaises(ValueError):
            r.intervals([7]*24, "dynamic", 64)

    def test_gates(self):
        plan = r.design()
        self.assertEqual(len(plan), 74)
        self.assertEqual(Counter(j["kind"] for j in plan.values())["judge"], len(r.METHODS))
        self.assertEqual(len(r.METHODS), 16)
        seen = set()
        for name, job in plan.items():
            dep = job.get("needs", [])
            self.assertTrue(set(dep+job.get("after", [])) <= seen)
            seen.add(name)
            x = rf_batch26.task(name, job)
            if not job.get("cpu"):
                self.assertTrue(x["alone"])
            if job["kind"] == "judge":
                self.assertEqual(dep, [job["source"]])
                self.assertEqual(job["python"], "py40")
                self.assertEqual(plan[dep[0]]["direction"], 1)
            if job["kind"] == "train":
                self.assertEqual(job["seeds"], list(r.IDS))
                self.assertEqual(job["updates"], 64)
                if job["method"] in r.exchange26.OUTPUTS:
                    self.assertIn(f"fit-{round(10*job['dt'])}", dep)
                if job["backend"] == "route":
                    self.assertIn(f"route-{round(10*job['dt'])}", dep)
            if job["kind"] == "source":
                self.assertEqual(job["hold"][-1], r.EXCHANGE)
        self.assertEqual([j["label"] for j in plan.values() if j.get("direction") == 2],
                         list(reversed(r.REPEAT)))
        self.assertEqual(set(r.calibration.TRAIN) & set(r.IDS), set())

    def test_counterexample(self):
        refs = {"a": [{"act": 1}, {"act": 2}], "b": [{"act": 2}, {"act": 1}]}
        copy1 = copy.deepcopy(refs)
        self.assertIsNone(r.mismatch(refs, copy1))
        copy1["a"][1]["act"] = 4
        copy1["b"][0]["act"] = 7
        self.assertEqual(r.mismatch(refs, copy1)["step"], 1)
        with self.assertRaises(ValueError):
            r.mismatch(refs, {"b": copy1["b"]})

    def test_routing(self):
        self.assertEqual(relay26.check_schedule([0, 1, 127, 128, 129, 257], 128), (0, 1, 1, 1, 2, 3))
        row = dict(first=None, ratio=.91, loop_s=3.)
        table = dict(packed=[row, row], overlap=[dict(row, ratio=.4, loop_s=1.), dict(row, ratio=.99)])
        self.assertEqual(r.choose_route(table, True), "packed")
        self.assertEqual(r.choose_route(table, False), "original")
        table["packed"] = [dict(row, first={"field": "request"}), row]
        self.assertEqual(r.choose_route(table, True), "original")
        table["overlap"] = [row]
        self.assertEqual(r.choose_route(table, True), "original")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "D54 CPU Torch")
    def test_policy_local_random(self):
        import torch as t
        t.set_num_threads(1)
        class Random:
            rule = "random"
        def random(ids):
            p = SimpleNamespace(device=t.device("cpu"), slot=[dict(seed=i, update=448+i) for i in ids])
            return relay26.ranks(Random(), p, None, None, None)
        a, b = random([3, 4, 5]), random([7, 6, 4, 3])
        self.assertTrue(t.equal(a[0], b[3]) and t.equal(a[1], b[2]))
        self.assertFalse(t.equal(b[2], b[3]))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "D54 CPU Torch")
    def test_replay_tail(self):
        import torch as t
        t.set_num_threads(1)
        class Engine:
            n = 4
            sub = 10
            def __init__(self):
                self.u = t.zeros((4, 2))
                self.over = t.zeros(4, dtype=t.long)
                self.xy = t.zeros((10, 4, 2))
                self.q = self.u.clone()
                self.v = self.q.clone()
                self.wrench = self.warm = self.q.clone()
                self.q0 = self.v0 = t.zeros(2)
                self.pos, self.trace = self.xy.clone(), self.xy.clone()
                self.mw = SimpleNamespace(OverflowType=SimpleNamespace(ITERATIONS=2, LS_ITERATIONS=4),
                                          reset_data=lambda *a: None)
                self.mask = t.zeros(4, dtype=t.bool)
                self.model = self.data = self.mask_wp = None
                self.failure = False
            def carry(self):
                return dict(q=self.q)
            def step(self, cmd, bias, down):
                self.u.copy_(cmd)
                self.q += self.u
                self.xy.copy_(self.q)
                self.over[0] = int(self.failure)
        a = object.__new__(relay26.Relay)
        a.q = t.arange(24).reshape(12, 2).float()
        a.u = t.full((12, 2), .25)
        a.over = t.zeros(12, dtype=t.long)
        a.next_q, a.next_v, a.next_warm = [a.q.clone() for _ in range(3)]
        a.xy, a.pos, a.trace = [t.zeros(10, 12, 2) for _ in range(3)]
        a.padding = {10: t.ones(4, dtype=t.bool)}
        engine = Engine()
        ids = t.tensor([0, 3, 7, 8, 10])
        expected = a.q.clone()
        expected[ids] += .25
        issues = a._run(ids, engine, a.u, t.zeros(12), t.zeros(12))
        self.assertTrue(t.equal(a.next_q, expected))
        self.assertTrue(t.equal(a.xy[:, ids], expected[ids].expand(10, -1, -1)))
        self.assertFalse(bool(t.stack(issues).any()))
        engine.failure = True
        self.assertTrue(bool(t.stack(a._run(ids, engine, a.u, t.zeros(12), t.zeros(12))).any()))


if __name__ == "__main__":
    unittest.main()
