from pathlib import Path
import importlib.util
import unittest
from tools import rf_results26 as calc
from tools import rf_opportunity26 as branches
from tools.rf_pool import read

DATA=Path(__file__).resolve().parents[1]/"data/review26"


class Receipts(unittest.TestCase):
    def test_work(self):
        z=read(DATA/"verify-results.json")
        self.assertEqual(z["n"],64)
        self.assertEqual(sum(v["matched"] for v in z["judge"].values()),432)
        self.assertTrue(all(q["exact"] and q["counts"][0]==q["counts"][1] for q in z["warnings"].values()))
        self.assertTrue(all(v["all_orders_lower"]<=v["lower"] for r in
            read(DATA/"value-results.json")["layers"].values() for v in r["actor_sse"]["signed_against"].values()))
        self.assertTrue(set(branches.PARENTS).isdisjoint(set(branches.v.TRAIN)|set(branches.v.TEST)))

    def test_archive_completion(self):
        early=read(DATA/"p08.json")["releases"]
        missing={k:r for col in early.values() for k,r in col["rows"].items() if "ledger_ids" not in r}
        readback=read(DATA/"p08-readback.json")
        self.assertEqual(missing.keys(),readback.keys())
        for k,r in missing.items():
            self.assertEqual(r["raw_sha256"],readback[k]["result_sha256"])
            self.assertEqual(r["tar_sha256"],readback[k]["tar_sha256"])
            self.assertEqual(len(readback[k]["matches"]),1)
        d=read(DATA/"additional.json")
        self.assertEqual(len(d),116)
        self.assertTrue(all(x["refs"] or x.get("full_gh_read") or x.get("payload_checked") for x in d.values()))

    @unittest.skipUnless(importlib.util.find_spec("numpy"),"needs numpy")
    def test_paired_resampling(self):
        r=calc.bootstrap([3,6,9,12],[2,4,6,8])
        self.assertEqual(r["ratio_interval"],[1.5,1.5])
        self.assertEqual(r["lower"],0)
        self.assertEqual(r["higher"],4)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"torch")
    def test_static_composition(self):
        import torch as t
        s=t.randn(32*512)
        rank=branches.fixed_mask_scores(s,"post_signed",t.rand(32,512))
        mask=branches.value26.select(rank)
        self.assertTrue(t.equal(mask[0],mask[-1]))
        a={"value":t.zeros_like(s)}
        b={"value":t.ones_like(s)}
        c={"value":(~mask).flatten().float()}
        self.assertIsNone(branches.consistency(t,a,b,c,mask[0],[]))
        c["value"][4]=9
        self.assertEqual(branches.consistency(t,a,b,c,mask[0],[])["unequal"],1)
