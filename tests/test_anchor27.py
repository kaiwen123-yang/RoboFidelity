import unittest
from tools import rf_anchor27 as anchor, rf_batch26 as batch


class Anchor(unittest.TestCase):
    def test_algorithms_and_roster(self):
        self.assertEqual(anchor.K, 6)
        for mode, nw, procs, width in (("B0", 6, 4, 1), ("B1", 1, 3, 8)):
            roster = anchor.waves(mode)
            self.assertEqual(len(roster), nw)
            self.assertTrue(all(len(wave) == procs for wave in roster))
            self.assertTrue(all(len(proc) == width for wave in roster for proc in wave))
            self.assertEqual([s for wave in roster for proc in wave for s in proc], list(range(2319025, 2319049)))
            d = anchor.design(mode)
            self.assertEqual(d[mode]["waves"], roster)
            self.assertEqual(d[mode]["updates"]*d[mode]["worlds"]*32*24, 201326592)
            self.assertEqual([x["step"] for x in d.values() if x["kind"] == "judge"], list(range(64, 513, 64)))
            self.assertEqual(len(d), 10)
            self.assertEqual(d[mode+"-report"]["needs"], list(d)[:-1])
            for k, x in d.items():
                self.assertEqual(x["python"], "py40")
                if x["kind"] != "report":
                    self.assertTrue(batch.task(k, x)["alone"])
        with self.assertRaises(ValueError):
            anchor.waves("shortcut")
