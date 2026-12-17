"""Offline invariants of the equal-budget swap audit. No Torch or assets needed."""
import csv
from hashlib import sha256
import json
import math
import unittest

from tools.rf_swap import BLOCK, OUTPUT, QUOTA, ROOT, SEEDS, STEPS, TIE, WORLD, layouts, signs


class SwapAuditTest(unittest.TestCase):
    def test_balanced_and_disjoint(self):
        self.assertNotEqual(layouts(SEEDS["development"]), layouts(SEEDS["held_out"]))
        for seed in SEEDS.values():
            anchors = layouts(seed)
            for step in range(STEPS):
                for pair in (0, 2):
                    ids = []
                    for n in (pair, pair + 1):
                        changes = anchors[n][step]
                        seats = {a for a, _ in changes}
                        self.assertEqual(len(seats), QUOTA)
                        for a, b in changes:
                            ids.extend((a, b))
                            self.assertNotIn(b, seats)
                            self.assertEqual(len((seats - {a}) | {b}), QUOTA)
                    self.assertEqual(sorted(ids), list(range(WORLD)))

    def test_tie_and_finite(self):
        self.assertEqual(signs([-1., 0., TIE, -TIE, 1.]), dict(improved=1, worse=1, tied=3))
        with self.assertRaises(ValueError):
            signs([float("nan")])

    def test_reconstruct_records(self):
        saved = json.loads((OUTPUT / "summary.json").read_bytes())
        self.assertEqual(saved["seeds"], SEEDS)
        bundles = json.loads((ROOT / "data/bundles.json").read_bytes())["bundles"]
        for policy in ("coupled", "peak"):
            record = saved[policy]
            self.assertEqual(record["panel_sha256"],
                             bundles["learning-panels.zip"]["members"][record["panel"]][1])
            self.assertEqual(record["weights_sha256"],
                             bundles["go2-inputs.zip"]["members"][f"review2/{policy}.pt"][1])
            path = OUTPUT / (policy + ".csv")
            self.assertEqual(sha256(path.read_bytes()).hexdigest(), record["csv_sha256"])
            with path.open(encoding="utf8", newline="") as fh:
                reader = csv.DictReader(fh)
                for split, seed in SEEDS.items():
                    data = []
                    for k, table in enumerate(layouts(seed)):
                        for t, changes in enumerate(table):
                            for a, b in changes:
                                row = next(reader)
                                self.assertEqual(row["split"], split)
                                self.assertEqual([int(row[f]) for f in ("layout","time","out","in")],
                                                 [k, t, a, b])
                                held = split == "held_out"
                                self.assertEqual(bool(row["predicted_F"]), held)
                                self.assertEqual(bool(row["gain_Q"]), held and policy == "coupled")
                                data.append(row)
                    outcomes = record["splits"][split]["outcomes"]
                    for ref, totals in outcomes.items():
                        gains = [float(row["gain_"+ref]) for row in data]
                        self.assertEqual(signs(gains), totals)
                        if split == "development":
                            continue
                        chosen = [v for v, row in zip(gains, data)
                                  if float(row["predicted_F"]) > TIE]
                        self.assertEqual(signs(chosen), record["direction"][ref]["predicted_positive"])
                        joint = record["opportunity"][ref]
                        self.assertEqual(len(joint), 4*STEPS//BLOCK)
                        width = BLOCK * QUOTA
                        for idx, (k, i, before, best, count, total, after_gain) in enumerate(joint):
                            self.assertEqual((k, i), divmod(idx, STEPS//BLOCK))
                            batch = data[idx*width:(idx+1)*width]
                            which = [float(row["gain_F"]) for row in batch]
                            values = gains[idx*width:(idx+1)*width]
                            self.assertEqual(best, values[which.index(max(which))])
                            selected = [v for x, v in zip(which, values) if x > TIE]
                            self.assertEqual(count, len(selected))
                            self.assertTrue(math.isclose(total, sum(selected), abs_tol=1e-15))
                            self.assertGreaterEqual(before - after_gain, -1e-15)
                self.assertIsNone(next(reader, None))

    def test_archived_baseline(self):
        saved = json.loads((OUTPUT / "summary.json").read_bytes())
        for policy, ref in (("coupled", "Q"), ("peak", "F")):
            frozen = json.loads((ROOT / f"studies/adaptive/virtual_{policy}.json").read_bytes())
            choices = saved[policy]["choices"]
            for name in ("td", "score", "velocity"):
                self.assertEqual(len(choices[name][ref]), 10)
                for row, block in zip(choices[name][ref], frozen["blocks"]):
                    self.assertAlmostEqual(math.sqrt(row[0]), block[ref][name][1], places=9)
                    self.assertAlmostEqual(row[2], block[ref][name][3], places=10)


if __name__ == "__main__":
    unittest.main()
