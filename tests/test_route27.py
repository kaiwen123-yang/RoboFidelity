import copy
import unittest

from robofidelity.router27 import NUMERICS, dispatch_capacity, accounting
from tools import rf_batch26 as batch, rf_route27 as r


class MixedReplay(unittest.TestCase):
    def test_no_physics_relaxation_in_bucket_rule(self):
        self.assertEqual(NUMERICS["seven"][0::3], NUMERICS["strict"][0::3])
        self.assertEqual([dispatch_capacity(n, (128,512)) for n in r.GRID], [128]*4+[512]*5)
        calls = [(n, dispatch_capacity(n, (128,512))) for n in r.GRID]
        result = accounting(calls)
        self.assertEqual(result["requested"], sum(r.GRID))
        self.assertEqual(result["launches"], 10)
        self.assertEqual(result["large_batches"], 7)
        self.assertEqual(result["slots"], 3*128+7*512)
        self.assertEqual(result["padding"], result["slots"]-sum(r.GRID))
        with self.assertRaises(ValueError):
            dispatch_capacity(-1, (128,512))

    def test_pairing(self):
        plan = r.design()
        seen = set()
        for key, job in plan.items():
            self.assertTrue(set(job.get("needs", [])+job.get("after", [])) <= seen)
            if not job.get("cpu"):
                self.assertTrue(batch.task(key, job)["alone"])
            seen.add(key)
        for b in (1, 2):
            self.assertEqual([j["version"] for j in plan.values() if j.get("block") == b],
                             list(r.MODES if b == 1 else r.MODES[::-1]))
        self.assertEqual(len(plan), 21)

    def test_no_speed_credit_for_numerical_drift(self):
        rows = {f"probe-{b}-{m}": dict(trajectory={"s": [dict(x=m[:2])]}, inside_s=2.,
                   loop_s=.9 if m.endswith("two") else 1.) for m in r.MODES for b in (1,2)}
        self.assertEqual(r.choose(rows)["selected"], dict(strict="strict-two", seven="seven-two"))
        rows["probe-2-strict-two"]["trajectory"]["s"][0]["x"] = "different"
        rows["probe-2-seven-two"]["loop_s"] = .97
        self.assertEqual(r.choose(rows)["selected"], dict(strict="strict-small", seven="seven-small"))
        del rows["probe-1-strict-small"]
        self.assertFalse(r.choose(rows)["eligible"])

    def test_guard_is_per_tier(self):
        ref = {s: dict(termination=0, fraction=.2, speed_mps=[0]*3, position_m=[0]*3, force_N=[0]*3)
               for s in ("10", "2")}
        self.assertTrue(r.admissible(ref, ref))
        for tier in ("10", "2"):
            for k in r.LIMIT:
                candidate = copy.deepcopy(ref)
                if k == "fraction":
                    candidate[tier][k] += .02
                else:
                    candidate[tier][k][1] = 1.001*r.LIMIT[k]
                self.assertFalse(r.admissible(candidate, ref))
            candidate = copy.deepcopy(ref)
            candidate[tier]["termination"] = 1
            self.assertFalse(r.admissible(candidate, ref))
