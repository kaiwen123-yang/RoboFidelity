from pathlib import Path
import unittest

from tools import rf_layouts02 as analyzer


class CompletedLayouts(unittest.TestCase):
    def test_raw_and_cost(self):
        base=Path(__file__).resolve().parents[1]/"data/review02"
        d=analyzer.read(base/"lean-layouts.json")
        self.assertEqual(d["plan"],analyzer.read(base/"lean02.json")["plan"])
        self.assertIsNone(d["formal_speedup"])
        observed=d["actual"]
        self.assertEqual(analyzer.compare(observed),d["comparisons"])
        for k,r in observed.items():
            self.assertEqual((r["n"],r["retained"],r["strict_gap"],r["excess_falls"]),(9,5,438,324))
            self.assertEqual(r["work"],4*r["high"])
            self.assertAlmostEqual(r["with_validation_s"],r["online_with_setup"]+r["pilot_and_build_s"])
            self.assertTrue(r["identity_match"]["eligible"])
            self.assertEqual(r["identity_match"]["changed_snapshots"],[])
            self.assertEqual(set(map(int,r["raw"])),set(analyzer.STEPS))
            for u,v in r["raw"].items():
                self.assertEqual(v["original"],v["measured"])
                self.assertEqual(v["measured"],observed["direct"]["raw"][u]["measured"])
            self.assertEqual([q[0] for q in r["history"] if q[3]>=6][0],448)
            self.assertAlmostEqual(r["online_with_setup"],r["raw"]["448"]["returned"]-r["started"],places=5)
            self.assertEqual(r["first_use_reference_s"],0.)
            self.assertIsNone(r["matched_speedup"])
        self.assertLess(observed["direct"]["online_with_setup"],observed["dynamic"]["online_with_setup"])
        self.assertLess(observed["dynamic"]["online_with_setup"],observed["waves"]["online_with_setup"])
