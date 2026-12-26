import itertools
import unittest
from collections import Counter

try:
    import numpy as np
except ImportError:
    np = None

from robofidelity import exchange26 as ex
from tools import rf_exchange26 as study


class PairedExchange(unittest.TestCase):
    @unittest.skipIf(np is None, "NumPy")
    def test_permutation_average_and_random_partner(self):
        # Six worlds, one row each. Every possible split into two minibatches and every
        # completion of the other three low-fidelity worlds is enumerated explicitly.
        x = np.array([[-1., 1.], [-2., 4.], [4., 3.], [1., -2.], [-7., -9.], [8., 1.]])
        samples = np.square(x).sum(1)
        own, gap = ex.targets(samples, x, 6, 3, 2)
        np.testing.assert_allclose(own, samples)
        def cost(mask):
            z = np.zeros_like(x)
            z[list(mask)] = x[list(mask)]
            values = []
            for a in itertools.combinations(range(6), 3):
                batches = (list(a), list(set(range(6))-set(a)))
                values.append(sum(np.square(z[b].sum(0)).sum() for b in batches))
            return np.mean(values)
        costs = {tuple(q): cost(q) for q in itertools.combinations(range(6), 4)}
        for i, j in itertools.combinations(range(6), 2):
            values = []
            for others in itertools.combinations(set(range(6))-{i, j}, 3):
                values.append(costs[tuple(sorted((*others, i)))]-costs[tuple(sorted((*others, j)))])
            self.assertAlmostEqual(np.mean(values), gap[i]-gap[j])
        self.assertTrue((gap < 0).any())

    @unittest.skipIf(np is None, "NumPy")
    def test_same_world_multiple_samples(self):
        x = np.array([[[2., 1.], [-1., 0.]], [[1., -3.], [1., 4.]], [[1., -3.], [-5., 4.]]])
        energy = np.square(x).sum((1, 2))
        total = x.sum(1)
        for batch in [1, 2, 3, 6]:
            own, signed = ex.targets(energy, total, 6, batch, 1)
            values = []
            for a in itertools.permutations(range(6)):
                w = np.zeros_like(x)
                w[:2] = x[:2]
                rows = w.reshape(6, 2)[list(a)].reshape(-1, batch, 2)
                values.append(np.square(rows.sum(1)).sum())
            rho, _ = ex.exposure(6, batch, 3, 1)
            self.assertAlmostEqual(own[0]+own[1]+2*rho*(total[0]@total[1]), np.mean(values))
            if batch == 1:
                np.testing.assert_allclose(energy, signed)
        for args in [(6, 4, 3, 1), (5, 1, 3, 1), (6, 3, 3, 0), (6, 3, 3, 3)]:
            with self.assertRaises(ValueError):
                ex.exposure(*args)

    def test_independence_and_dependencies(self):
        jobs = study.design()
        self.assertEqual(Counter(v["kind"] for v in jobs.values()),
                         dict(label=192, fit=6, paired=72, screen=72))
        self.assertFalse(set(study.TRAIN) & set(study.TEST))
        self.assertNotIn(2319022, (*study.TEST, *study.TRAIN))
        seen = set()
        limits = [k for k, j in jobs.items() if "hold" not in j and "after" not in j]
        self.assertEqual(len(limits), 3)
        for k, j in jobs.items():
            self.assertTrue(j["cpu"] and j["python"] == "py40")
            self.assertTrue(set(j.get("needs", [])) <= seen)
            self.assertTrue(set(j.get("after", [])) <= seen)
            if j["kind"] == "fit":
                self.assertEqual([(jobs[n]["seed"], jobs[n]["rep"]) for n in j["needs"]],
                                 list(itertools.product(study.TRAIN, range(4))))
            if j["kind"] == "paired":
                self.assertIn(j["seed"], study.TEST)
                self.assertEqual([jobs[n]["code"] for n in j["needs"]], [4, 10])
                self.assertEqual({jobs[n]["age"] for n in j["needs"]}, {j["age"]})
            if j["kind"] == "screen":
                self.assertEqual(jobs[j["needs"][0]]["age"], 448)
            seen.add(k)
        self.assertEqual(len(set(ex.FEATURES)), len(ex.FEATURES))

    def test_noise_and_selection(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("Torch on D54")
        t.set_num_threads(1)
        z = [study.draws(t, 2319001, 256, k)[0] for k in range(5)]
        self.assertTrue(all(t.equal(q[0], z[0][0]) for q in z))
        self.assertEqual(len({study.fingerprint(q[1:]) for q in z}), 5)
        g = t.Generator().manual_seed(93)
        x = t.randn((3, 512, len(ex.FEATURES)), generator=g)
        y = t.randn((3, 4, 512, 2), generator=g).double()
        y[..., 0] = y[..., 0].abs()
        fit = ex.tensor_model(ex.fit(x, y), "cpu")
        solo = ex.predict(x[0], fit)
        combo = ex.predict(x[[2, 0, 1]].flatten(0, 1), fit)
        self.assertTrue(t.equal(solo, combo[512:1024]))
        keep = ex.score_mask(combo.T.reshape(-1, 512))
        self.assertTrue(bool((keep.sum(1) == 128).all()))
        tied = ex.score_mask(t.zeros(2, 512))
        self.assertTrue(bool(tied[:, :128].all() and not tied[:, 128:].any()))
        with self.assertRaises(ValueError):
            ex.fit(x, y[:, :3])
        with self.assertRaises(ValueError):
            ex.score_mask(solo)


if __name__ == "__main__":
    unittest.main()
