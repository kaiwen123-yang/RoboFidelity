"""Verify the descriptive pulse audit separately from any prospective outcomes."""
import json
from pathlib import Path
from itertools import combinations
import unittest
from tools import rf_retrospective30 as report

ROOT=Path(__file__).resolve().parents[1]


class Retrospective(unittest.TestCase):
    def test_uniform_without_replacement(self):
        rows=[dict(seed=i,decision=448,low_flag=i%2==0,fade_flag=i==3,low=False,fade=False,final=[a,b])
              for i,(a,b) in enumerate(((2,0),(-3,-2),(2,1),(1,-4),(0,2)))]
        cards=report.matched_last(rows)
        for key,card in cards.items():
            for i,name in enumerate(("strict","fall")):
                v=card[name]
                chosen=[r for r in rows if (r["fade_flag"] or r["low_flag"] if key=="either" else r[key+"_flag"])]
                self.assertEqual(len(chosen),card["n"])
                self.assertEqual(sum(r["final"][i] for r in chosen),v["change"])
                all_sums=[sum(r["final"][i] for r in q) for q in combinations(rows,card["n"])]
                self.assertEqual(len(all_sums),v["subsets"])
                self.assertAlmostEqual(sum(all_sums)/len(all_sums),v["random_mean"])
                count=sum(int(x>=v["change"] if i==0 else x<=v["change"]) for x in all_sums)
                self.assertAlmostEqual(count/len(all_sums),v["uniform_as_good_or_better"])
        with self.assertRaises(ValueError):
            report.matched_last(rows+[rows[0]])

    def test_stored_pairs(self):
        d=ROOT/"data/review30"
        p=json.loads((d/"pulses.json").read_bytes())
        a=json.loads((d/"calibration.json").read_bytes())
        self.assertEqual(p["forecast"],a["model_sha256"])
        self.assertEqual(p["source_plans"]["scan30"],a["plan"])
        self.assertTrue(a["paired"]["eligible"])
        self.assertIsNone(p["formal_speedup"])
        rows=p["paired"]
        self.assertEqual(len(rows),len(set((r["seed"],r["decision"]) for r in rows)))
        self.assertEqual(sum(len(r["arms"]) for r in rows),p["original"])
        self.assertEqual(report.matched_last(rows),p["matched_last"])
        self.assertEqual(report.digest(rows),p["all"])
        self.assertEqual(p["by_time"]["448"]["all"]["identities"],p["identities"])
        self.assertTrue(all(r["after64"]==r["final"] for r in rows if r["decision"]==448))
        for k,v in p["by_time"].items():
            self.assertEqual(v,report.digest([r for r in rows if r["decision"]==int(k)]))
