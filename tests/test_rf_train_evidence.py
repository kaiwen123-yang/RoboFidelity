"""Reconcile the Go2 pilot's compact evidence, with no external dependencies."""
from collections import Counter
import hashlib
import itertools
import json
import math
import unittest

from robofidelity.rf_train import ROOT, SOLVERS, learner_source, sha
from tools.rf_train_compare import SHAPES, VECTORS, clocks


class TestTrainEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = ROOT / "data/rf_train"
        a = json.loads((folder / "anchor.json").read_bytes())
        cls.anchor = a
        cls.trials = {t["result_sha256"]:t for t in a["trials"]}
        cls.pairs = a["pairs"]

    def test_identity_and_clocks(self):
        self.assertEqual(self.anchor["schema"], "rf-train-1")
        self.assertFalse(self.anchor["failures"])
        self.assertEqual(len(self.trials), len(self.anchor["trials"]))
        self.assertEqual(Counter(t["solver"] for t in self.trials.values()), Counter((*SOLVERS, "stock")))
        history = json.loads((ROOT/"data/v3_long/control/historical-starts.json").read_bytes())["coupled"]
        adapter = sha(ROOT/"robofidelity/rf_train.py")
        learner = hashlib.sha256(learner_source(True).encode()).hexdigest()
        for t in self.trials.values():
            self.assertEqual((t["seed"], t["arm"], t["updates"]), (8013, "coupled", 12))
            self.assertEqual((t["adapter"], t["learner"]), (adapter, learner))
            self.assertEqual(t["clocks"], clocks(12))
            self.assertEqual(t["initial"], {k:history[k] for k in t["initial"]})
            self.assertEqual(t["totals"]["partial"], 150)
            self.assertEqual(set(t["actor_snapshots"]), {"1", "12"})
            self.assertEqual(t["actor_final"], t["actor_snapshots"]["12"])
            for key in ("probe_sha256","progress_sha256","start_sha256","result_sha256","final_checkpoint"):
                self.assertRegex(t[key], r"^[0-9a-f]{64}$")

    def test_all_pairs(self):
        keys = {frozenset(pair) for pair in itertools.combinations(self.trials,2)}
        self.assertEqual(len(keys), len(self.pairs))
        self.assertEqual(keys,{frozenset((p["left"],p["right"])) for p in self.pairs})
        for p in self.pairs:
            left, right = self.trials[p["left"]], self.trials[p["right"]]
            self.assertFalse(p["mismatched"])
            for key in ("source_sha256", "stack_sha256", "seed", "arm", "updates"):
                self.assertEqual(left[key],right[key])
            self.assertEqual(p["solvers"], [left["solver"], right["solver"]])
            arrays = p["probe"]["arrays"]
            self.assertEqual(set(arrays), {*SHAPES, *VECTORS})
            for k in ("initial", "ids", "done"):
                self.assertTrue(arrays[k]["bytes_equal"])
            for k, d in arrays.items():
                self.assertEqual(d["n"], math.prod(SHAPES[k]) if k in SHAPES else 60607)
                self.assertEqual(d["changed"] == 0, d["first"] is None)
                if d["left_norm"]:
                    self.assertAlmostEqual(d["delta_norm"]/d["left_norm"], d["relative"])
                if d["cosine"] is not None:
                    self.assertLessEqual(abs(d["cosine"]),1)
            events = p["probe"]["events"]
            for e in events.values():
                self.assertEqual(e["left"]-e["lost"]+e["gained"],e["right"])
                self.assertLessEqual(e["lost"]+e["gained"],e["n"])
            self.assertEqual(events["swap"]["left"], left["first"]["exchange_events"])
            self.assertEqual(events["swap"]["right"], right["first"]["exchange_events"])
            self.assertEqual(events["swap"]["lost"] + events["swap"]["gained"], arrays["swap"]["changed"])
            for step, a in p["actors"].items():
                self.assertEqual(a["bytes_equal"], left["actor_snapshots"][step] == right["actor_snapshots"][step])

    def test_which_ablations_agree(self):
        identical = [p for p in self.pairs if not p["different_actor_snapshots"]]
        self.assertEqual([p["solvers"] for p in identical], [["order_cone","fixed"]])
        self.assertEqual(identical[0]["different_updates"], 0)
        self.assertTrue(all(x["bytes_equal"] for x in identical[0]["probe"]["arrays"].values()))
        stock, = [p for p in self.pairs if p["solvers"] == ["stock","stock"]]
        self.assertEqual(stock["different_updates"], 12)
        self.assertEqual(stock["probe"]["arrays"]["swap"]["changed"], 3)

    def signals(self):
        for name in ("stock-stock-8013-2", "stock-fixed-8013-1", "order-order_cone-8013-1",
                     "order_cone-fixed-8013-1"):
            yield json.loads((ROOT/"data/rf_train/signals"/(name+".json")).read_bytes())

    def test_signal_identities_and_real_updates(self):
        cases = set()
        for result in self.signals():
            self.assertEqual(result["schema"], "rf-signal-paths-1")
            self.assertEqual(result["script"], sha(ROOT/"tools/rf_signal_paths.py"))
            self.assertEqual((result["seed"],result["arm"]), (8013,"coupled"))
            self.assertEqual((result["worlds"],result["decisions"],result["minibatch"],
                              result["adam_steps"],result["actor_parameters"]), (512,16384,2048,32,23948))
            keys = result["result_sha256"]
            left, right = (self.trials[k] for k in keys)
            self.assertEqual(result["initial"], left["initial"])
            self.assertEqual(result["probe_sha256"], [left["probe_sha256"], right["probe_sha256"]])
            self.assertEqual(result["solvers"], [left["solver"],right["solver"]])
            cases.add(tuple(result["solvers"]))
            pair, = [p for p in self.pairs if [p["left"],p["right"]] == keys]
            arrays = pair["probe"]["arrays"]
            self.assertEqual(result["swap_mismatches"],arrays["swap"]["changed"])
            for key in ("update","first_unclipped","adv","returns","exp_avg","exp_avg_sq"):
                for field, value in result["observed_gpu"][key].items():
                    self.assertEqual(value,arrays[key][field])
            # Same initialization cancels from the two actor displacement vectors.
            self.assertAlmostEqual(result["observed_gpu"]["actor_update"]["delta_norm"],
                                   pair["actors"]["1"]["delta_norm"], places=7)
        self.assertEqual(cases, {("stock","stock"),("stock","fixed"),("order","order_cone"),
                                 ("order_cone","fixed")})

    def test_reconstruction_and_signals(self):
        for r in self.signals():
            for recon in r["reconstruction"].values():
                self.assertLess(recon["bootstrap"]["max_abs"], 1.2e-7)
                for k in ("gpu_vs_cpu","gpu_vs_cpu_recorded_targets"):
                    self.assertLess(recon[k]["actor_update"]["relative"], 5.2e-7)
            observed = r["observed_cpu"]["actor_update"]
            self.assertAlmostEqual(observed["relative"],r["observed_gpu"]["actor_update"]["relative"],places=6)
            switches = r["substitutions"]
            self.assertEqual(switches["only_labels"]["adv"]["changed"], 0)
            self.assertEqual(switches["all_signals"]["adv"],r["observed_cpu"]["adv"])
            if not observed["delta_norm"]:
                self.assertEqual(r["solvers"],["order_cone","fixed"])
                self.assertTrue(all(not s["actor_update"]["changed"] for s in switches.values()))
                continue
            labels, swap = switches["only_labels"], switches["only_swap"]
            self.assertLess(labels["actor_gradient"]["relative"], swap["actor_gradient"]["relative"])
            self.assertGreater(labels["actor_update"]["relative"], swap["actor_update"]["relative"])
            for change in switches.values():
                m = change["actor_update"]
                cosine = m["delta_cosine_to_observed_cpu"]
                if cosine is not None:
                    ratio = m["delta_norm"]/observed["delta_norm"]
                    self.assertAlmostEqual(1 + ratio*ratio - 2*ratio*cosine,
                                           m["residual_relative_to_observed_cpu"]**2)
