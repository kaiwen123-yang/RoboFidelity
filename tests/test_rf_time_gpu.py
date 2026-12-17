"""Standard-library checks for all raw timing blocks."""
import hashlib
import json
from pathlib import Path
import statistics
import unittest


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()


class TemporalTiming(unittest.TestCase):
    def test_balanced_times_and_budgets(self):
        files=list((ROOT/"data/rf_time_gpu").glob("*.json"))
        widths=set()
        for path in files:
            d=json.loads(path.read_bytes())
            widths.add(d["n"])
            self.assertEqual(d["source"],sha("tools/rf_time_gpu.py"))
            self.assertEqual(d["input_code"],sha("tools/rf_gpu.py"))
            self.assertEqual(d["versions"],["4.2.0","4.2.0","1.20.0"])
            self.assertEqual(len(d["blocks"]),8)
            self.assertEqual(d["positions"]["periodic"],list(range(0,32,4)))
            self.assertEqual(d["positions"]["clustered"],[4,5,6,7,20,21,22,23])
            self.assertEqual(d["positions"]["base"],list(range(32)))
            self.assertEqual(d["positions"]["coarse"],[])
            for col in zip(*d["blocks"],strict=True):
                self.assertCountEqual([v["method"] for v in col],list(d["positions"])*2)
            pairs=[]
            for block in d["blocks"]:
                pairs.append({r["method"]:r["ms"] for r in block})
                for r in block:
                    self.assertGreater(r["ms"],0)
                    self.assertEqual(r["hash"],d["warm"][r["method"]]["hash"])
                    self.assertEqual(r["warning_end"],0)
                    for side in ("min","max"):
                        self.assertAlmostEqual(r["time_"+side],.64,delta=.00005)
            for k,s in d["summary"].items():
                self.assertEqual(statistics.median(r[k] for r in pairs),s["median_ms"])
                saving=statistics.median(100*(1-r[k]/r["base"]) for r in pairs)
                self.assertAlmostEqual(saving,s["median_saving_pct"])
                self.assertEqual(sum(r[k]<r["base"] for r in pairs),s["faster"])
        self.assertEqual(widths,{512,2048,4096})
