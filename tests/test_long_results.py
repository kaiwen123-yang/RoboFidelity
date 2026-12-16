"""Regression tests for the distinction between performance and reproducibility."""
import copy
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import long_results as lr


class LongRun(unittest.TestCase):
    def test_a_is_equal_work_and_same_checkpoint_files_as_f(self):
        ref, _ = lr.verify_stage("reference")
        a, _ = lr.verify_stage("long-A")
        f, _ = lr.verify_stage("long-F")
        self.assertEqual(a["metrics"]["actions"], ref["metrics"]["actions"])
        self.assertLess(a["metrics"]["wall_s"], ref["metrics"]["wall_s"])
        paired = {row["arm"]: row for row in f["records"] if row["seed"] == 8013}
        for anchor in a["records"]:
            other = paired[anchor["arm"]]
            for t in lr.CP:
                suffix = f"/update-{t:06d}.pt"
                self.assertEqual(a["files"][anchor["path"] + suffix], f["files"][other["path"] + suffix])

    def test_different_denominators(self):
        r = lr.report(("reference", "long-F"))
        reference, f = r["reference"], r["long-F"]
        self.assertEqual(f["policies"], 6 * reference["policies"])
        self.assertTrue(math.isclose(f["inclusive_gain"] * f["wave_wall_ratio"], 6))
        self.assertLess(f["steady_rate_per_policy"], reference["steady_rate_per_policy"])
        self.assertLess(f["card_s_per_policy"], reference["card_s_per_policy"])
        self.assertGreater(f["wall_s"], reference["wall_s"])
        self.assertEqual((f["matched_log_pairs"], f["matched_checkpoint_pairs"], f["matched_fields"]),
                         (2048, 36, 324))
        self.assertEqual(f["identical_archives"], 0)

    def test_clock_fields_are_excluded_but_gradient_and_counts_are_not(self):
        log = [{"update": 1, "grad_norm": 1.5, "counts": {"falls": 0}, "elapsed_s": 2.0}]
        baseline = lr.audit.loghash(log)
        log[0].update(elapsed_s=14., checkpoint={"name":"other.pt"}, at="another time")
        self.assertEqual(lr.audit.loghash(log), baseline)
        log[0]["grad_norm"] += 1e-12
        self.assertNotEqual(lr.audit.loghash(log), baseline)
        log[0]["grad_norm"] = 1.5
        log[0]["counts"]["falls"] = 1
        self.assertNotEqual(lr.audit.loghash(log), baseline)

    def test_checkpoint_receipt_tampering_rejected(self):
        stage = "long-F"
        records = lr.read(lr.OUT / (stage + ".json"))
        proof = lr.read(lr.OUT / (stage + ".weights.json"))
        key = next(iter(proof["sources"]))
        for field in ("typed_group_digest", "file_sha256"):
            fake = copy.deepcopy(proof)
            fake["sources"][key][field] = "0" * 64
            with self.subTest(field=field), patch.object(lr, "read", return_value=fake):
                with self.assertRaises(AssertionError):
                    lr.weight_evidence(stage, records)
