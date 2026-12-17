"""Read-only checks of historical weight bindings and new E12 evaluations."""
import copy
import unittest

from tools.rf_long_summary import (BASE, GROUPS, SEEDS, TRACE, analyze, load,
                                   paired, paired_counts, verify_cases)


class TestLongEvaluation(unittest.TestCase):
    def test_direction_and_denominators(self):
        self.assertEqual(paired_counts([1,1,0,0],[0,1,1,0]),
                         dict(n=4,stock=2,fixed=2,lost=1,gained=1,delta_pp=0.))
        result = analyze()
        self.assertEqual(load(BASE/"paired.json"),result)
        self.assertEqual([r["seed"] for r in result["pairs"]],list(SEEDS))
        self.assertEqual(result["pooled"]["n"], 6*320)
        for key in ("stock","fixed"):
            self.assertEqual(result["events_all384"][key]["n"],6*384)
            self.assertEqual(result["pooled"][key],sum(result["groups"][g][key] for g in GROUPS))
        for row in result["pairs"]:
            counts = row["strict"]
            self.assertEqual(counts["stock"]-counts["lost"]+counts["gained"],counts["fixed"])
        self.assertEqual(result["improved"]+result["worse"]+result["tied"],len(SEEDS))
        self.assertAlmostEqual(result["mean_delta_pp"],sum(result["leave_one_seed_out_mean_pp"].values())/6)

    def test_identity_and_failures(self):
        a = load(BASE/"stock-8013.json")
        b = load(BASE/"fixed-8013.json")
        self.assertEqual(set(a["trace_sha256"]), TRACE)
        changed = copy.deepcopy(a)
        changed["cases"]["exchange_joint"][0] = not changed["cases"]["exchange_joint"][0]
        with self.assertRaisesRegex(ValueError,"strict event"):
            verify_cases(changed)
        with self.assertRaisesRegex(ValueError,"unmatched seed"):
            paired(a,dict(b,seed=8015))
        b["cases"]["stop"][0] += 1
        with self.assertRaisesRegex(ValueError,"different scenario"):
            paired(a,b)

    def test_independent_file_bindings(self):
        r = analyze()["solo"]
        self.assertEqual(set(r),{"stock-8013","fixed-8013","stock-8015","fixed-8015"})
        self.assertTrue(all(x["same_actor"] for x in r.values()))
        for name,row in r.items():
            self.assertEqual(row["same_checkpoint"],name!="fixed-8013")
            self.assertTrue(row["cases_equal"] and row["all384_equal"])
            self.assertFalse(row["mismatched_traces"])

    def test_8015_failures_are_kept(self):
        report = analyze()
        pair, = [p for p in report["pairs"] if p["seed"]==8015]
        self.assertEqual((pair["strict"]["stock"],pair["strict"]["fixed"]),(185,0))
        self.assertEqual(pair["fell_all384"],[86,384])
        self.assertEqual(report["solo"]["fixed-8015"]["fell"],384)
        phases = pair["failure_phase"]["fixed"]
        self.assertEqual([phases[k] for k in ("fall_pre","fall_wait","fall_early","fall_late",
                                                "nonstop_falls")],[128,90,30,72,64])
        self.assertEqual(phases["stop_fall_endpoint_ms"],[2160,4220,8880])
