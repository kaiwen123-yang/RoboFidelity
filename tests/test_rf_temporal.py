"""CPU archive and arithmetic checks for whole-batch temporal budgets."""
import json
import math
import unittest

from tools import rf_temporal as audit


class TemporalBudgetTest(unittest.TestCase):
    def test_budget_and_deadline(self):
        self.assertEqual(audit.online([0.]*32,1.),(list(range(24,32)),8))
        self.assertEqual(audit.online([2.]*32,1.),(list(range(8)),0))
        self.assertEqual(audit.online([1.]*32,1.),(list(range(0,32,4)),0))
        self.assertEqual(audit.best([1.]*32),list(range(8)))
        for bad in ([0.]*31,[float("nan")]*32):
            with self.assertRaises(ValueError):
                audit.online(bad,1.)

    def test_causal_prefix(self):
        # Changing unseen scores cannot affect selection through the split.
        values = [0.,0.,1.,0.,2.,0.,1.,0.]*4
        picks = list(audit.stream(values,1.))
        for i in range(33):
            self.assertEqual(list(audit.stream(values[:i]+[3.]*(32-i),1.))[:i],picks[:i])

    def test_paired_evidence(self):
        stored = json.loads(audit.OUT.read_bytes())
        refs = json.loads((audit.ROOT/"data/bundles.json").read_bytes())["bundles"]
        self.assertEqual((stored["seed"],stored["update"],stored["fine_positions"]),(8011,512,128))
        for p in audit.LEVELS:
            report = stored[p]
            previous = json.loads((audit.ROOT/f"studies/adaptive/virtual_{p}.json").read_bytes())
            self.assertEqual(report["panel_sha256"],
                             refs["learning-panels.zip"]["members"][report["panel"]][1])
            self.assertEqual(report["checkpoint_sha256"],
                             refs["go2-inputs.zip"]["members"][f"review2/{p}.pt"][1])
            blocks = report["blocks"]
            self.assertEqual([b["block"] for b in blocks],list(range(10)))
            self.assertEqual(sum(x["swap_disagreements"] for x in blocks),38 if p=="coupled" else 12)
            for entry,prior in zip(blocks,previous["blocks"],strict=True):
                self.assertTrue(all(0<=n<=8 for n in entry["forced"].values()))
                choices = entry["choices"]
                for key,row in choices.items():
                    if key.startswith("time_"):
                        self.assertEqual(len(set(row["mask"])),8)
                        self.assertEqual(row["mask"],sorted(row["mask"]))
                        self.assertTrue(all(0<=tick<32 for tick in row["mask"]))
                    else:
                        self.assertEqual(len(bytes.fromhex(row["mask"])),32)
                    for ref in entry["greedy_order"]:
                        rel,absolute,kl,miss = row[ref]
                        self.assertTrue(rel>=0 and absolute>=0 and kl>=-1e-12 and 0<=miss<=512)
                for ref,order in entry["greedy_order"].items():
                    chosen = choices["time_oracle_"+ref]
                    self.assertEqual(chosen["mask"],sorted(order))
                    self.assertEqual(len(entry["greedy_squared_absolute"][ref]),8)
                    self.assertTrue(math.isclose(chosen[ref][1]**2,
                        entry["greedy_squared_absolute"][ref][-1],rel_tol=1e-10))
                for ref,arm in prior.items():
                    for name in ("td","score","velocity"):
                        self.assertAlmostEqual(choices["world_"+name][ref][0],arm[name][1],places=9)
            self.assertEqual(audit.aggregate(blocks),report["summary"])


if __name__=="__main__":
    unittest.main()
