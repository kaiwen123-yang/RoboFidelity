"""Cross-check 8 independent starts and the linked same-trajectory substitutions."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import statistics
import unittest

from tools.rf_replicates import SEEDS, design
from robofidelity.rf_train import ROOT, sha

FOLDER = ROOT/"data/rf_train"


class FirstEight(unittest.TestCase):
    def test_repeats_and_signals(self):
        result = json.loads((FOLDER/"first8.json").read_bytes())
        self.assertFalse(result["failures"])
        self.assertEqual(Counter((r["solver"],r["seed"]) for r in result["trials"]),
                         Counter((solver,seed) for solver,seed,_ in design()))
        self.assertEqual(len(result["pairs"]), 224)
        self.assertEqual(len(set(r["initial"]["initial_sha256"] for r in result["trials"])),8)
        for seed in SEEDS:
            trials = {r["result_sha256"]:r for r in result["trials"] if r["seed"]==seed}
            self.assertEqual(len(trials),8)
            pairs = {frozenset((p["left"],p["right"])):p for p in result["pairs"] if p["seed"]==seed}
            self.assertEqual(set(pairs),{frozenset(x) for x in combinations(trials,2)})
            for p in pairs.values():
                self.assertFalse(p["mismatched"])
                self.assertEqual(p["updates"],1)
                same = set(p["solvers"]).issubset({"order_cone","fixed"})
                self.assertEqual(same, not p["different_actor_snapshots"])
                self.assertEqual(same, all(x["bytes_equal"] for x in p["probe"]["arrays"].values()))
            for method, rep in (("stock",2),("fixed",1)):
                row = json.loads((FOLDER/"sig8"/f"{method}-{seed}-{rep}.json").read_bytes())
                self.assertEqual((row["seed"],row["adam_steps"],row["solvers"]),(seed,32,["stock",method]))
                self.assertEqual(row["script"],sha(ROOT/"tools/rf_signal_paths.py"))
                left,right = row["result_sha256"]
                self.assertEqual(row["probe_sha256"],[trials[h]["probe_sha256"] for h in (left,right)])
                pair = pairs[frozenset((left,right))]
                self.assertEqual(row["swap_mismatches"],pair["probe"]["arrays"]["swap"]["changed"])
                for side in ("anchor","donor"):
                    self.assertLess(row["reconstruction"][side]["gpu_vs_cpu"]["actor_update"]["relative"],1e-6)

    def test_signal_order(self):
        for method, greater in (("stock",7),("fixed",6)):
            rows = [json.loads(f.read_bytes()) for f in (FOLDER/"sig8").glob(method+"*.json")]
            self.assertEqual(len(rows),8)
            for field, count in (("actor_gradient",greater),("actor_update",0)):
                def bigger(row):
                    sub = row["substitutions"]
                    return sub["only_swap"][field]["relative"] > sub["only_labels"][field]["relative"]
                self.assertEqual(sum(map(bigger, rows)),count)
            median = statistics.median(row["observed_gpu"]["actor_update"]["relative"] for row in rows)
            self.assertAlmostEqual(median*100, .71023 if method=="stock" else .72404,places=5)
