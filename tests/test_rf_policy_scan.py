"""Verify the CPU actor diagnostics against the stored inputs and per-world fields."""
import json
import math
import unittest

from tools.rf_policy_scan import MATRIX, OUTPUT, weights
from tools import rf_policy_rollout as rollout


class TestPolicyScan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        manifest = weights.read(weights.TABLE)
        weights.validate(manifest)
        cls.ids = {r["name"]: r for r in manifest["models"]}
        cls.rows = json.loads(OUTPUT.read_bytes())

    def test_all_actors(self):
        self.assertEqual(self.rows["schedule"], MATRIX)
        self.assertEqual(set(self.rows["models"]), set(self.ids))
        self.assertEqual([self.rows["joints"][j] for j in (2, 5)], ["FL_calf", "FR_calf"])
        for name, model in self.rows["models"].items():
            for key in ("actor", "checkpoint"):
                self.assertEqual(model[key], self.ids[name][key])
            self.assertEqual(len(model["sigma"]), 12)
            self.assertAlmostEqual(sum(model["sigma"])/12, model["mean_sigma"])
            for key, p in model["panels"].items():
                self.assertEqual(p["n"], 384 if key == "initial" else 10240)
                self.assertFalse(p["clipped_coordinates"])
                self.assertLess(p["max_quadrature_change_rad"], 1.e-8)
                self.assertAlmostEqual(math.hypot(p["predicted_noise_rms_rad"], p["changed_mean_rms_rad"]),
                                       p["total_rms_rad"])
                self.assertAlmostEqual(p["saturation"]["0.95"]["deterministic"], sum(p["joint_saturation95"])/12)

    def test_contrasts(self):
        for seed, panels in self.rows["paired"].items():
            for key, row in panels.items():
                x, y = [self.rows["models"][k+"-"+seed]["panels"][key] for k in ("fixed", "stock")]
                for i, d in enumerate(row["signed_mean_rad"]):
                    self.assertAlmostEqual(d, x["deterministic_joint_mean_rad"][i]-y["deterministic_joint_mean_rad"][i])
                self.assertAlmostEqual(row["rms_rad"]**2, sum(v*v for v in row["rmse_by_joint_rad"])/12)
        self.assertGreater(self.rows["paired"]["8015"]["initial"]["signed_mean_rad"][2], .30)
        self.assertLess(self.rows["paired"]["8015"]["sync"]["rms_rad"], self.rows["paired"]["8012"]["sync"]["rms_rad"])

    def test_rollout_inputs_and_termination(self):
        obs = {}
        noises = {}
        for group, path in (("main", rollout.FILE), ("pathways", rollout.PATHWAYS), ("fresh", rollout.FRESH)):
            r = json.loads(path.read_bytes())
            self.assertEqual((r["n"], r["t"], r["serial"], r["mujoco"]), (32, 600, 1, "4.0.0"))
            self.assertEqual(r["checkpoints"], {k: self.ids[k]["checkpoint"] for k in ("fixed-8015", "stock-8015")})
            self.assertEqual(len(r["plan"]), 32)
            for left, right in zip(r["plan"][::2], r["plan"][1::2], strict=True):
                self.assertEqual(left[2], -right[2])
                self.assertEqual(left[3:6], right[3:6])
            self.assertEqual([(x["name"], x["rule"], x["seed"]) for x in r["results"]], list(rollout.jobs(group)))
            for a in r["results"]:
                self.assertEqual(obs.setdefault(group, a["initial_obs"]), a["initial_obs"])
                self.assertEqual(noises.setdefault(a["seed"], a["noise_sha256"]), a["noise_sha256"])
                self.assertEqual(a["fell"], sum(bool(k & 3) for k in a["bits"]))
                self.assertEqual(a["joint"], sum(bool(k & 4) for k in a["bits"]))
                self.assertEqual(a["warnings"], 0)
                for j, name in ((3, "before_stop"), (4, "before_restart")):
                    self.assertEqual(a[name], sum(bool(k & 3) and first < plan[j]
                                                  for k, first, plan in zip(a["bits"], a["first"], r["plan"], strict=True)))
                for bit, first, (h, _, _, up) in zip(a["bits"], a["first"], a["terminal_pose"], strict=True):
                    self.assertEqual(bit == 0, first == 600)
                    if bit:
                        self.assertEqual(bool(bit & 1), h < .12)
                        self.assertEqual(bool(bit & 2), up < .36)
        self.assertEqual(obs["main"], obs["pathways"])
        self.assertNotEqual(obs["main"], obs["fresh"])
        self.assertEqual(len(set(noises.values())), len(rollout.NOISE)+1)
