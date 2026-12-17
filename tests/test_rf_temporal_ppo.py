"""Verify the complete 8 x 4 Go2 rollout experiment without hardware."""
import unittest

from tools.rf_temporal_ppo_summary import DEST, FINE, ORDER, load, verify


class TemporalUpdates(unittest.TestCase):
    def test_first_updates(self):
        report=verify()
        self.assertEqual(report,load(DEST/"summary.json"))
        self.assertEqual(len(report["rows"]),24)
        self.assertEqual(report["groups"]["periodic"]["wins_over_low"],8)
        self.assertEqual(report["groups"]["clustered"]["wins_over_low"],6)

    def test_matching_and_warnings(self):
        warnings=[]
        for seed in range(8231,8239):
            r=load(DEST/f"seed-{seed}.json")
            for mode in ORDER:
                rec=r["conditions"][mode]
                self.assertEqual(rec["counts"]["falls"]+rec["counts"]["joint_limit_events"],0)
                if rec["counts"]["warn_any"]:
                    warnings.append((seed,mode,rec["counts"]["warn_any"]))
                if mode!="base":
                    x=r["vs_base"][mode]
                    first_coarse=next(i for i in range(32) if i not in FINE[mode])
                    self.assertEqual(x["arrays"]["raw"]["first"][0],first_coarse+1)
                    self.assertGreater(x["actor_update"]["cosine"],.9999)
        self.assertEqual(warnings,[(8235,"periodic",1)])
