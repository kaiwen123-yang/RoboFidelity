"""Offline regression guard for RoboFidelity's research question and acceptance units."""
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


class ResearchContract(unittest.TestCase):
    def test_entry_points(self):
        for path in ("README.md","AGENTS.md","docs/plan.md","docs/research.md"):
            self.assertIn("RESEARCH.md",(ROOT/path).read_text(encoding="utf8")[:600],path)
        doc = (ROOT/"RESEARCH.md").read_text(encoding="utf8")
        for phrase in ("计算加速","误差","逐世界","CUDA","CPU–GPU","最快合格固定档",
                       "首次达标用时","每 GPU 小时","失败","复现","公共时钟"):
            self.assertIn(phrase,doc)

    def test_decisions_and_denominators(self):
        spec = json.loads((ROOT/"config/acceleration.json").read_bytes())
        self.assertEqual(spec["objective"],["time_to_qualified_policy","qualified_policies_per_gpu_hour"])
        self.assertEqual(spec["contributions"],["error_to_learning","adaptive_gpu_solver",
                                               "reproducible_dynamic_parallelism"])
        self.assertEqual(spec["baseline"],"fastest_qualified_batched_fixed")
        self.assertEqual(spec["algorithm"]["decision_unit"],"policy_world_action")
        self.assertTrue(spec["algorithm"]["private_world_ids"] and spec["algorithm"]["identity_before_batching"])
        self.assertEqual(spec["algorithm"]["clock_role"],"comparator")
        self.assertEqual(spec["algorithm"]["online_inputs"],"pre_solve_only")
        self.assertEqual(spec["current"]["platform"],"Go2")
        self.assertIsNone(spec["current"]["deadline"])
        self.assertEqual(spec["speed"]["min_saving_pct"],15)
        self.assertFalse(spec["speed"]["allow_shared_gpu_claim"])
        self.assertTrue(spec["speed"]["report_failures"] and spec["speed"]["require_balanced_orders"])
        self.assertTrue({"independent_evaluation","packing","selection","ppo","simulation","synchronization"}
                        <=set(spec["speed"]["include"]))
        self.assertEqual(spec["quality"],dict(success=816,out_of=960,per_panel=256,panel_size=320,
            max_falls=11,fall_cases=1152,nonfinite=0,joint_limits=0,consecutive=2,max_loss_pp=2,
            max_fall_increase_pp=0))
