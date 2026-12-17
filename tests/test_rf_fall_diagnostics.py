"""Read the compact 8015 records, without GPU or simulation packages."""
import copy
import unittest

from tools import rf_fall_check as check


class DiagnosticTests(unittest.TestCase):
    def test_joint_complement_and_memory(self):
        rows=check.reconcile()
        for key, expected in {"front":[5,7,5],"others":[381,382,383],
                              "plant_only":[14,11,14],"memory_only":[382,381,380]}.items():
            self.assertEqual([v[key] for v in rows.values()], expected)

    def test_mirror_and_termination(self):
        main=check.load(check.DATA/"front23017.json")["arms"]
        for name,side in (("mean",1),("mirror",-1)):
            self.assertEqual(main[name]["tilt_only"],384)
            self.assertTrue(all(s*side>0 for s in main[name]["first_fall_values"]["roll_sine"]))
        bad=copy.deepcopy(main["mean"])
        bad["first"][0]=600
        with self.assertRaises(ValueError):
            check.check_termination(bad)

    def test_tolerance_is_not_a_rescue(self):
        data=check.load(check.DATA/"closedT.json")
        self.assertEqual(len(data["arms"]),6)
        for k,v in data["arms"].items():
            self.assertEqual(set(v),{"4","6","8","10"})
            if k=="fixed-512":
                self.assertTrue(all(row["causes"]["tilt_only"]==384 for row in v.values()))
                self.assertEqual(v["10"]["all384"]["warnings"],1)
        self.assertEqual(data["contrasts"]["stock-384"]["6"]["added"],1)
        self.assertEqual(data["contrasts"]["stock-384"]["6"]["removed"],1)
