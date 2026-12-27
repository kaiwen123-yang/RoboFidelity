"""Calendar-free paired native learning study, including the single-world metric identity."""
from collections import Counter
from importlib.util import find_spec
from itertools import combinations
import unittest

from tools import rf_history27 as study, rf_batch26 as batch
from robofidelity import history27 as metric, exchange26 as ex


class History(unittest.TestCase):
    def test_independent_populations_and_dag(self):
        reg = study.design()
        self.assertEqual(Counter(x["kind"] for x in reg.values()),
                         dict(sample=48, fit=3, hold=24, train=480, panel=480, pair=48))
        groups = list(map(set, (study.TRAIN, study.VALID, study.TEST)))
        self.assertEqual(list(map(len, groups)), [16, 8, 24])
        self.assertFalse(any(a & b for a, b in combinations(groups, 2)))
        seen = set()
        for key, job in reg.items():
            self.assertEqual(batch.task(key, job)["lane"], "cpu")
            self.assertEqual(job["python"], "py40")
            self.assertTrue(set(job.get("needs", [])) <= seen)
            if job["kind"] == "fit":
                self.assertEqual([reg[k]["seed"] for k in job["needs"]], list(study.TRAIN))
            if job["kind"] == "pair":
                self.assertEqual(set(reg[k]["arm"] for k in job["needs"]), set(study.ARMS))
                self.assertTrue(all(reg[k]["kind"] == "panel" and reg[k]["order"] == job["order"] and
                                    reg[k]["seed"] == job["seed"] for k in job["needs"]))
            if job["kind"] == "train":
                self.assertEqual((job["age"], job["updates"]), (448, 20))
                self.assertIn(job["seed"], study.TEST)
            seen.add(key)

    @unittest.skipUnless(find_spec("torch"), "Torch CPU on D54")
    def test_uniform_partition_identity(self):
        import torch as t
        t.set_num_threads(1)
        # Two steps on three worlds, three actions, four last-layer coordinates.
        g = t.Generator().manual_seed(2712)
        a = t.randn(2, 3, 3, generator=g, dtype=t.double)
        x = t.randn(2, 3, 4, generator=g, dtype=t.double)
        d = t.rand(3, 4, generator=g, dtype=t.double)
        result = metric.diagonal_energy(a, x, d, 3)
        values = a[..., None]*x[:, :, None, :]
        exact = []
        for ids in combinations(range(6), 3):
            mask = t.zeros(6, dtype=t.bool)
            mask[list(ids)] = True
            plus = (values*mask.view(2, 3, 1, 1)).sum(0)
            rest = values.sum(0)-plus
            exact.append(((plus.square()+rest.square())*d).sum((1, 2)))
        t.testing.assert_close(result, t.stack(exact).mean(0), rtol=1e-12, atol=1e-12)
        with self.assertRaisesRegex(ValueError, "partition"):
            metric.diagonal_energy(a, x, d, 4)

    @unittest.skipUnless(find_spec("torch"), "Torch CPU on D54")
    def test_selection_has_no_partner_or_absolute_scale(self):
        import torch as t
        t.set_num_threads(1)
        g = t.Generator().manual_seed(17)
        x = t.randn(4, 512, len(ex.FEATURES), generator=g, dtype=t.double)
        y = t.rand(4, 512, 2, generator=g, dtype=t.double)
        fit = metric.tensor_model(metric.fit(x, y), "cpu")
        alt = metric.tensor_model(metric.fit(x, y*t.arange(1, 9).reshape(4, 1, 2)), "cpu")
        t.testing.assert_close(fit["beta"], alt["beta"])
        rows = ex.predict(x[0], fit)
        self.assertTrue(t.equal(rows, ex.predict(x.flip(0).flatten(0, 1), fit)[-512:]))
        take = ex.score_mask(rows.T)
        self.assertEqual(take.sum(1).tolist(), [128, 128])
        with self.assertRaises(ValueError):
            ex.tensor_model(metric.fit(x, y), "cpu")
