"""Recompute the frozen selection from checked-in receipts without D54 or a GPU."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import unittest
from robofidelity import fuse_plan as plan, cost_plan

ROOT=Path(__file__).resolve().parents[1]
F=ROOT/"data/fuse20"
C=ROOT/"data/cost21"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


class Selection(unittest.TestCase):
    def test_both_orders(self):
        report=read(F/"screen38.json")
        self.assertEqual(sha(ROOT/"tools/rf_fifth22.py"),report["source"])
        self.assertEqual(sha(F/"plan.json"),report["plan"])
        self.assertEqual(sha(F/"selection.json"),report["selection"])
        scores={}
        exact={}
        for i in (1,2):
            path=F/f"s{i}-audit.json"
            block=report["blocks"][str(i)]
            self.assertEqual(block["audit"],sha(path))
            audit=read(path)
            rows=block["runs"]
            self.assertEqual(list(sorted(rows,key=lambda k:rows[k]["start"])),
                             list(plan.SCREEN if i==1 else reversed(plan.SCREEN)))
            self.assertEqual(sum(v["local_states"] for v in rows.values()),304)
            self.assertTrue(all(v["shared"] for v in rows.values()))
            self.assertEqual({k:r["train_s"] for k,r in rows.items()},audit["times"])
            self.assertEqual(rows["period"]["steps"],rows["both"]["steps"])
            self.assertEqual(rows["both"]["steps"],196608000)
            self.assertEqual(rows["fastfine"]["steps"],314572800)
            proofs=block["proofs"]
            self.assertEqual(len(proofs),12)
            self.assertEqual(proofs.keys(),audit["comparisons"].keys())
            for name,v in proofs.items():
                original=audit["comparisons"][name]
                self.assertEqual(original["reference"],f"s{i}-"+v["reference"])
                self.assertTrue(original["exact"] and v["recomputed"] and v["exact"])
                self.assertEqual(rows[name]["masks"],rows[v["reference"]]["masks"])
            scores[i]=audit["times"]
            exact[i]={k:v["exact"] for k,v in proofs.items()}
        chosen=plan.select(scores,exact)
        jobs=plan.expand(chosen)
        self.assertEqual(read(F/"selection.json"),dict(**chosen,jobs=jobs,order=list(jobs)))
        self.assertEqual(chosen["candidates"],report["eligibility"])
        self.assertEqual(chosen["winner"],report["winner"])
        self.assertEqual(report["winner"],"both")
        self.assertEqual(len(jobs),16)
        self.assertEqual(list(jobs),report["long"])
        for k,comparisons in report["contrasts"].items():
            for other,v in comparisons.items():
                delta=[100*(1-s[k]/s[other]) for s in scores.values()]
                self.assertEqual(v["saved_pct"],delta)
                self.assertAlmostEqual(v["mean_saved_pct"],mean(delta))

    def test_follow_on(self):
        data=read(C/"first30.json")
        self.assertEqual(sha(F/"selection.json"),data["fifth"])
        self.assertEqual(sha(C/"plan.json"),data["sixth"])
        self.assertGreater(data["delta_s"],0)
        self.assertEqual(data["started"]-data["selected"],data["delta_s"])
        arms=[k[3:] for k in read(C/"plan.json")["sequence"][:30]]
        self.assertEqual(set(arms),set(data["receipts"]))
        self.assertEqual(set(data["proofs"]),{k for k in arms if cost_plan.twin(k)})
        for k,v in data["proofs"].items():
            self.assertTrue(v["exact"])
            self.assertEqual(v["reference"],cost_plan.twin(k))
            self.assertEqual(data["receipts"][k]["masks"],data["receipts"][v["reference"]]["masks"])
