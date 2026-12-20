"""Independent checks of the private quotas and offline c02 fork reductions."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/opportunity20"
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def read(path):
    return json.loads(path.read_bytes())


class Receipts(unittest.TestCase):
    def test_sources_and_baselines(self):
        result = read(DATA / "report.json")
        for file, digest in result["sources"].items():
            self.assertEqual(hashlib.sha256((ROOT / file).read_bytes()).hexdigest(), digest)
        self.assertEqual(result["steps_per_policy"], 50 * (320 + result["high_per_policy"]))
        source = read(ROOT / "data/speed20/budget/report.json")
        for key, record in result["results"].items():
            methods = record["methods"]
            for now, before in (("world_event", "event25"), ("world_uniform", "uniform25"),
                                ("world_score", "fixed_learn")):
                for field in ("path", "tail", "harm", "event_recall"):
                    self.assertAlmostEqual(methods[now][field], source["results"][key]["summary"][before][field])
            for row in methods.values():
                self.assertAlmostEqual(record["all_low"] + row["harm"] - row["positive"], row["path"])
                self.assertAlmostEqual(sum(row["seed_gap"]) / 8, row["path"] - record["targets"]["uniform25"])
            for frontier in record["public_lists"].values():
                self.assertEqual(len(frontier["at_80"]), 20)  # A single split cannot sum to 80.
                for row in frontier["at_80"]:
                    self.assertEqual(sum(row["k"]), 80)
                    self.assertEqual(len(row["k"]), 20)
                    self.assertEqual(row["executions"], 260 + 13 * sum(0 < k < 16 for k in row["k"]))
                    self.assertAlmostEqual(row["path"], sum(frontier["fixed_k"][k] for k in row["k"]) / 20)
            self.assertGreater(record["high_worse"], 0)
            self.assertGreater(methods["world_score"]["worse_policies"], 0)


@unittest.skipUnless(HAS_NUMPY, "NumPy required to replay individual forks")
class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global np, op
        import numpy as np
        from tools import rf_opportunity20 as op

    def test_replay(self):
        result = json.loads(json.dumps(op.replay()), parse_float=lambda x: round(float(x), 11))
        self.assertEqual(result, read(DATA / "report.json"))

    def test_small_calendar_against_enumeration(self):
        curve = [.7, .52, .55, .4]
        actual, recover = op.public_table(curve, 4)
        expected = np.full_like(actual, np.inf)
        for allocation in itertools.product(range(4), repeat=4):
            index = sum(k in (1, 2) for k in allocation), sum(allocation)
            expected[index] = min(expected[index], sum(curve[k] for k in allocation) / 4)
        np.testing.assert_allclose(actual, expected)
        for s, n in np.argwhere(np.isfinite(expected)):
            allocation = recover(s, n)
            self.assertEqual(sum(allocation), n)
            self.assertEqual(sum(k in (1, 2) for k in allocation), s)
            self.assertAlmostEqual(sum(curve[k] for k in allocation) / 4, expected[s, n])

    def test_private_causal_choice_and_ties(self):
        votes = np.array([[0] * 20, [16] * 20, [3, 12, 1, 0, 11] * 4])
        for phase in range(16):
            mask = op.online_ticks(votes, phase)
            self.assertTrue((mask.sum(-1) == 5).all())
            self.assertTrue(mask[0, -5:].all() and mask[1, :5].all())
            for t in range(20):
                altered = votes[-1:].copy()
                altered[:, t:] = 16
                np.testing.assert_array_equal(op.online_ticks(altered, phase)[0, :t], mask[-1, :t])
        np.testing.assert_array_equal(op.ranks(np.array([3., 4., 4., 3.])), [2, 0, 1, 3])

    def test_hindsight_cannot_borrow_seats(self):
        clock = read(ROOT / "data/clock20/input.json")
        with np.load(DATA / "input.npz", allow_pickle=False) as arrays:
            for key, record in read(DATA / "report.json")["results"].items():
                gain = arrays[key + "_gain"]
                lo = np.asarray(clock["probes"][key]["path"])[..., 0].mean()
                # Sort each unit independently with Python, not the replay rank routine.
                for name, values, n in (("world", gain.reshape(-1, 16), 4),
                                        ("policy", gain.sum(3).reshape(-1, 20), 5),
                                        ("batch", gain.sum((1, 3)), 5),
                                        ("flex", gain.reshape(-1, 320), 80)):
                    saved = sum(sum(sorted(group)[-n:]) for group in values)
                    self.assertAlmostEqual(record["methods"][name + "_oracle"]["path"],
                                           lo - saved / gain.size)


if __name__ == "__main__":
    unittest.main()
