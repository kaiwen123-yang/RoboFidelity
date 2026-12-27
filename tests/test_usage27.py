from unittest import TestCase
from tools import rf_usage27 as usage


class Utilization(TestCase):
    def test_ignore_other_owners_and_boundaries(self):
        tests=[(0,15,"train","A"),(18,30,"judge","B")]
        obs=[(0,100,5),(2,80,4123),(5,70,2031),(17,100,99000),(22,20,51000),(29.1,80,16)]
        z=usage.report(tests,obs)
        self.assertEqual(z["samples"]["train"]["gpu_median"],75)
        self.assertEqual(z["samples"]["judge"]["memory_max_mib"],51000)
        self.assertEqual(z["gaps_s"],3)
        with self.assertRaises(ValueError):
            usage.report(tests+[(13.,19.,"train","bad")],obs)

    def test_signed_inputs(self):
        folder=usage.ROOT/"data/review27"
        raw=usage.json.loads((folder/"utilization.json").read_bytes())
        for name,q in raw.items():
            reg=usage.json.loads((folder.with_name("review"+name[-2:])/(name+".json")).read_bytes())
            self.assertEqual(q["source"]["plan"],reg["plan"])
            self.assertEqual(q["job_count"],sum(not j.get("cpu",False) for j in reg["jobs"].values()))
            self.assertAlmostEqual(q["span_s"],q["occupied_s"]+q["gaps_s"])
            self.assertAlmostEqual(q["occupied_s"],sum(q["by_stage_s"].values()))
            for sample in q["samples"].values():
                self.assertLessEqual(sample["gpu_median"],sample["max_gpu"])
                self.assertGreaterEqual(sample["gpu_mean"],sample["min_gpu"])
                self.assertLessEqual(sample["max_gpu"],100)
