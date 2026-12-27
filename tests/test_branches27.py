"""Ensure raw-branch checks cannot be passed by compensating errors in different windows."""
import hashlib
import importlib.util
import unittest

from tools import rf_branches27 as b


class Ledgers(unittest.TestCase):
    def test_no_silent_relaxation(self):
        r = dict(success=1, accepted=True, gaps=[.25])
        self.assertEqual(b.numerics(r, dict(r, gaps=[.25+1e-14])), 1)
        for bad in (dict(r, success=True), dict(r, accepted=False), dict(r, success=1.),
                    dict(r, gaps=[float("nan")]), dict(r, gaps=[.25+1e-11]), {}, dict(r, gaps=[])):
            with self.assertRaises(ValueError):
                b.numerics(r, bad)


@unittest.skipUnless(importlib.util.find_spec("numpy"), "raw replay requires NumPy")
class Branches(unittest.TestCase):
    def test_budget_and_clock(self):
        import numpy as np
        p = b.scoring.choose("periodic", "g1", 1, 0, None, None)
        data = np.tile(p, (512, 1, 1))
        def raw():
            return np.packbits(data, bitorder="little").tobytes()
        self.assertEqual(b.verify_quota("periodic", 1, raw()), 65536)
        with self.assertRaises(ValueError):
            b.verify_quota("stagger", 1, raw())
        data[0, 0, 1] = False
        data[1, 1, 1] = True
        self.assertEqual(data.sum(), 65536)
        with self.assertRaisesRegex(ValueError, "per-update budget"):
            b.verify_quota("periodic", 1, raw())
        data[:] = False
        data[:, :, :4] = True
        self.assertEqual(b.verify_quota("energy", 1, raw()), 65536)
        data[1, 27, 3:5] = [False, True]
        with self.assertRaisesRegex(ValueError, "roster duration"):
            b.verify_quota("energy", 1, raw())

    def test_ties_and_information(self):
        import numpy as np
        reference = hashlib.sha256(bytes([1])*128 + bytes(384)).hexdigest()
        self.assertEqual(b.ranking_digest(np.ones(512)), reference)
        with self.assertRaises(ValueError):
            b.ranking_digest(np.full(512, float("inf")))
        raw = np.ones((8, 5, 512))
        raw[1, 0, 15] = 2.
        with self.assertRaisesRegex(ValueError, "future-dependent"):
            b.branch_check(raw, np.ones((5, 512)), {}, set())

    def test_recover_exchange_target(self):
        import numpy as np
        rng = np.random.default_rng(27)
        a, c = rng.normal(size=(2, 8, 16, 4))
        y, constant, linear, quad, costs = b.scoring.label(a, c, mini=32)
        values = dict(y=y, constant=constant, linear=linear, quad=quad)
        data = {k: np.stack([v]*8) for k, v in values.items()}
        rows = [dict(min=costs.min(), mean=costs.mean(), max=costs.max(),
                     negative_personal=int((y[:, 0] < 0).sum()),
                     reference_check={} if i in (0, 3, 7) else None) for i in range(8)]
        count, checks = b.label_check(data, rows)
        self.assertEqual(count, 8*rows[0]["negative_personal"])
        self.assertEqual(len(checks), 3)
        data["y"][7, 1, 1] += 1e-3
        data["y"][7, 2, 1] -= 1e-3
        with self.assertRaisesRegex(ValueError, "balanced"):
            b.label_check(data, rows)
