"""Private clock invariants, exact PPO vote replay and independent receipt arithmetic."""
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import unittest

from robofidelity.clock20 import GrayClock, PublicClock, gray_thresholds, thresholds

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/clock20"
SPEED = ROOT / "data/speed20"
CLASSES = (PublicClock, GrayClock)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Clock(unittest.TestCase):
    def test_stream_identity_and_dyadic_strata(self):
        self.assertEqual(thresholds(0), (173, 417, 61, 318, 245, 481, 122, 373,
                                         133, 387, 11, 286, 220, 458, 79, 351))
        self.assertEqual(gray_thresholds(0), (45, 289, 189, 446, 117, 353, 250, 501,
                                              5, 259, 139, 414, 92, 330, 207, 479))
        before = random.getstate()
        for seed in (0, 1, 20261220):
            for generate in (thresholds, gray_thresholds):
                tau = [x for b in range(96) for x in generate(b, seed)]
                self.assertTrue(all(1 <= v <= 512 for v in tau))
                self.assertNotEqual(tau[:512], tau[512:1024])
                for width in (2, 4, 8, 16):
                    for j in range(0, len(tau), width):
                        self.assertEqual(sorted((v-1)*width//512 for v in tau[j:j+width]),
                                         list(range(width)))
                if generate is gray_thresholds:
                    for stride in (1, 2, 4, 8, 16, 32):
                        for offset in range(stride):
                            seq = tau[offset::stride]
                            for j in range(0, len(seq), 16):
                                self.assertEqual(sorted((v-1)//32 for v in seq[j:j+16]),
                                                 list(range(16)))
        self.assertEqual(before, random.getstate())

    def test_debt_edges_and_endpoint_votes(self):
        for cls in CLASSES:
            for bound in (1, 2, 4):
                limit = 512 * bound
                counts = list(range(513))
                for debt in (-limit, -limit+1, -512, 0, 512, limit-1, limit):
                    clock = cls(513, tick=32, debt=[debt]*513, bound=bound)
                    result = clock.step(counts)
                    self.assertIs(result[0], False)
                    self.assertIs(result[512], True)
                    for v, high in enumerate(result):
                        self.assertEqual(clock.debt[v], debt + v - 512*high)
                        self.assertLessEqual(abs(clock.debt[v]), limit)
                        if clock.forced[v]:
                            self.assertGreater(abs(debt + v - 512*(not high)), limit)

    def test_invalid_calls_do_not_advance(self):
        for cls in CLASSES:
            for kwargs in (dict(lanes=0), dict(lanes=1, bound=0), dict(lanes=1, tick=3),
                           dict(lanes=1, debt=[1025]), dict(lanes=1, forced=[1])):
                with self.assertRaises(ValueError):
                    cls(**kwargs)
            clock = cls(2)
            for bad in ([513, 0], [-1, 10], [0], [0, 1, 2], [12, 1.2]):
                with self.assertRaises((TypeError, ValueError)):
                    clock.step(bad)
                self.assertEqual((clock.tick, clock.debt, clock.forced), (0, [0, 0], [0, 0]))

    def test_resume_shuffle_and_peer_replacement(self):
        rng = random.Random(48201)
        data = [[rng.randrange(513) for _ in range(8)] for _ in range(1152)]
        for cls in CLASSES:
            batch = cls(8, seed=1)
            expected = [batch.step(row) for row in data]
            # A policy can leave a group, resume alone, or join a different layout.
            for cut in (1, 15, 16, 31, 32, 35, 511, 512, 513):
                group = cls(8, seed=1)
                for row in data[:cut]:
                    group.step(row)
                ids = [6, 4, 6, 2]
                c = cls(len(ids), seed=1, tick=cut, debt=[group.debt[i] for i in ids],
                        forced=[group.forced[i] for i in ids])
                solo = cls(1, seed=1, tick=cut, debt=[group.debt[6]])
                for row, target in zip(data[cut:], expected[cut:]):
                    self.assertEqual(c.step([row[i] for i in ids]), [target[i] for i in ids])
                    self.assertEqual(solo.step([row[6]]), [target[6]])
                self.assertEqual(c.debt, [batch.debt[i] for i in ids])
                self.assertEqual(c.forced, [batch.forced[i] for i in ids])


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = read(DATA / "input.json")
        cls.report = read(DATA / "report.json")

    def test_source_binding(self):
        self.assertEqual(sha(DATA / "input.json"), self.report["input"])
        for file, digest in self.report["code"].items():
            self.assertEqual(sha(ROOT / file), digest)
        for file, digest in self.data["budget"].items():
            self.assertEqual(sha(SPEED / "budget" / file), digest)
        src = read(SPEED / "budget/report.json")["sources"]
        self.assertEqual(len(self.data["sources"]), 26)
        for name, value in self.data["sources"].items():
            self.assertEqual(src[name], value)
            self.assertTrue(name.startswith("c02-"))
        row = self.data["ppo"]["r1-protected"]
        self.assertEqual(row["source"], sha(SPEED / "gpu/r1-protected.json"))
        x = read(SPEED / "gpu/r1-protected.json")
        self.assertEqual(row["votes"], [v for block in x["choices"] for v, _ in block])

    def test_fixed_work_and_history(self):
        for key, row in self.data["ppo"].items():
            r = self.report["continuous"][key]
            votes = row["votes"]
            self.assertEqual(len(votes), 256)
            masks = bytes(k >= 8 + 16*((13*t) % 32) for t, v in enumerate(votes) for k in v)
            self.assertEqual(hashlib.sha256(masks).hexdigest(), row["masks"])
            for name, cls in zip(("bound2", "crossed_bound2"), CLASSES):
                c = cls(8)
                choices = [c.step(v) for v in votes]
                rec = r["fixed_inputs"][name]
                self.assertEqual(hashlib.sha256(bytes(h for m in choices for h in m)).hexdigest(), rec["masks"])
                self.assertEqual(sum(any(m) and not all(m) for m in choices), rec["splits"])
                self.assertEqual(c.debt, [int(512*x) for x in rec["final_debt"]])
            q = r["quota"]
            floor = sum(max(x)-min(x) for x in q)
            self.assertEqual(floor, r["uncapped_minimum"]["splits"])
            self.assertEqual(r["capped_matched"]["public"]["masks"], r["fixed_inputs"]["bound2"]["masks"])
            for name, value in r["capped_matched"].items():
                self.assertEqual(value["high"], sum(map(sum, q)))
                self.assertLessEqual(value["prefix_max"], 2)
                self.assertGreaterEqual(value["splits"], floor)
                self.assertEqual(value["physics_graphs"], 10*(256 + value["splits"]))
                batches = value["solver_batches_by_width"]
                steps = sum(i*n*512 for group in batches for i, n in enumerate(group, 1))
                self.assertEqual(steps, value["substeps"])
                self.assertEqual(steps, (256*8 + value["high"])*512*50)
            # The public-vs-phase ordering reverses when the donor changes.
            p = r["donors"]["public"]["splits"]
            f = r["donors"]["registered_phase"]["splits"]
            self.assertLess(p["public"], p["registered_phase"])
            self.assertGreater(f["public"], f["registered_phase"])

    def test_sparse_paths_and_phase_reference(self):
        phase = read(SPEED / "gpu/phase.json")["rows"]
        self.assertEqual(self.data["indices"], list(range(0, 160, 8)))
        for old in phase:
            key = "L" + str(old["update"])
            r = self.report["sparse"][key]
            data = self.data["probes"][key]
            expected, hindsight, count = 0., 0., 0
            for a, arm in enumerate(data["k16"]):
                for i, counts in enumerate(arm):
                    q = (sum(min(15, max(1, k)) for k in counts) + 8) // 16
                    self.assertEqual(q, r["quota"][a][i])
                    pairs = data["path"][a][i]
                    expected += sum(l + (h-l)*q/20 for l, h in pairs)
                    hindsight += sum(l for l, _ in pairs) + sum(sorted(h-l for l, h in pairs)[:q])
                    count += q
            self.assertEqual(count, r["choices"])
            self.assertAlmostEqual(expected/2080, r["random"]["path"])
            self.assertAlmostEqual(hindsight/2080, r["matched"]["oracle"]["path"])
            self.assertAlmostEqual(r["aliases"]["phase"]["proposal"]["path"]["mean"],
                                   old["stats"]["common"]["mean_loss"])
            for value in r["matched"].values():
                self.assertGreaterEqual(value["splits"], r["random"]["shared_expected_splits"])
                self.assertGreaterEqual(value["path"], hindsight/2080 - 1e-12)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "NumPy required for quota projection")
    def test_quota_projection_from_independent_donors(self):
        import numpy as np
        from tools import rf_clock20 as replay
        rng = np.random.default_rng(7)
        v = rng.integers(0, 513, (256, 8))
        for bound in (1, 2):
            for cls in CLASSES:
                donor = replay.simulate(v, bound=bound, cls=cls)
                q = replay.by_rollout(donor)
                for proposal in (np.zeros_like(donor), np.ones_like(donor), ~donor, donor):
                    m = replay.matched(v, proposal, q, bound)
                    self.assertTrue(np.array_equal(q, replay.by_rollout(m)))
                    self.assertLessEqual(abs((v-512*m).cumsum(0)).max(), bound*512)
                    if proposal is donor:
                        self.assertTrue(np.array_equal(donor, m))


if __name__ == "__main__":
    unittest.main()
