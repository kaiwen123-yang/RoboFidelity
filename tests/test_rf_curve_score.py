"""Verify E12 movement, case linkage and scoring for the 8015 subset."""
import json
import unittest

from tools import rf_curve_score_summary as score


class CurveScoreTest(unittest.TestCase):
    def test_scores(self):
        rows = score.verify()
        self.assertEqual(len(rows),7)
        for name,d in rows.items():
            self.assertEqual(d["n"],320)
            self.assertLessEqual(d["exchange_joint"],d["directed_dense_joint"])
            self.assertLessEqual(d["post_switch_full"],d["full"])
            self.assertEqual(d["n_2s"],384)
            self.assertLessEqual(d["median_2s_m"],d["median_path_m"])
            if name.endswith("-384"):
                self.assertEqual(d["full"],d["post_switch_full"])

    def test_reject_mismatch(self):
        raw = score.load(score.DIR/"fixed-384.json")
        prior = score.load(score.PRIOR/"fixed-384.json")
        meta = next(r for r in score.load(score.curve.TABLE)["models"] if r["name"]=="fixed-384")
        for mutate in (
            lambda r:r.update(update=192),
            lambda r:r.update(strict=-1),
            lambda r:r["prior"].update(first=1),
            lambda r:r["first_2s"]["path_m"].__setitem__(0,-1),
            lambda r:r["first_2s"].update(complete_2s=0),
            lambda r:r["cases"]["first"].pop(),
        ):
            row = json.loads(json.dumps(raw))
            mutate(row)
            with self.assertRaises(ValueError):
                score.check_row(row,prior,meta)


if __name__=="__main__":
    unittest.main()
