"""Read the compact clock diagnostics and check all phases without Torch."""
import json
import math
import unittest

from tools.rf_clock_phase import FILE, RHO, project, squared, starts, summarize


class TestClockPhase(unittest.TestCase):
    def test_no_padding(self):
        self.assertEqual(starts(31, 32, 0), (0, 32))
        self.assertEqual(starts(31, 32, 1), (1,))
        self.assertFalse(starts(0, 1, 1))
        self.assertFalse(starts(318, 319, 1))
        with self.assertRaises(ValueError):
            squared(41, 41, 7)

    def test_analytic_one_tick(self):
        cross = 1 + sum(RHO**(2*i) for i in range(32))
        inside = 1 + (1-RHO)**2 * sum(RHO**(2*i) for i in range(31))
        self.assertAlmostEqual(squared(31, 32, 0), 1.6**2 * cross)
        self.assertAlmostEqual(squared(31, 32, 1), 1.6**2 * inside)
        self.assertAlmostEqual(squared(32, 31, 1), squared(31, 32, 1))

    def test_all_complete_blocks(self):
        r = json.loads(FILE.read_bytes())
        self.assertEqual(len(r["pairs"]), 53)
        self.assertEqual(len(r["edge_exclusions"]) + len(r["pairs"]), 60)
        self.assertEqual(summarize(r["pairs"]), r["summary"])
        self.assertEqual(summarize(r["fixed_pairs"]), r["fixed_summary"])
        for p, fixed in zip(r["pairs"], r["fixed_pairs"], strict=True):
            self.assertEqual(p["world_original_aligned"], fixed["world_original_aligned"])
            _, a, b = p["world_original_aligned"]
            self.assertEqual(p["crossing"], [i for i in range(32) if len(starts(a, b, i)) == 2])
            self.assertEqual(len(p["crossing"]), abs(a-b))
            self.assertEqual(len(p["phase_rows"]), 32)
            for phase, vals in enumerate(p["phase_rows"]):
                self.assertTrue(all(math.isfinite(x) and x >= 0 for x in vals))
                self.assertAlmostEqual(vals[0], squared(a, b, phase))
                pulse = project(a, b, phase, fixed["start"])
                for t in reversed(range(64)):
                    if t % 32 != 31:
                        pulse[t] += RHO*pulse[t+1]
                self.assertAlmostEqual(sum(x*x for x in pulse), vals[0])

    def test_counterexample(self):
        r = json.loads(FILE.read_bytes())
        p = next(p for p in r["pairs"] if p["world_original_aligned"] == [48, 158, 160])
        self.assertIn(0, p["crossing"])
        self.assertNotIn(18, p["crossing"])
        self.assertGreater(p["phase_rows"][0][0], p["phase_rows"][18][0])
        self.assertLess(p["phase_rows"][0][3], p["phase_rows"][18][3])
