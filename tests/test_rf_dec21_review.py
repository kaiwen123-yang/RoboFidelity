"""Offline checks; the checkpoint re-read was run on D54 with CUDA disabled."""
from robofidelity import joint20
import json
import unittest
import hashlib
from tools import rf_dec21_view as view


class FirstBlock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d=json.loads(view.DATA.read_bytes())
        cls.b=cls.d["block1"]

    def test_bindings(self):
        for name,h in self.d["plans"].items():
            self.assertEqual(hashlib.sha256((view.ROOT/"data"/name/"plan.json").read_bytes()).hexdigest(),h)
        self.assertEqual(len(self.d["prior"]),14)
        self.assertEqual(set(self.b),set(view.NAMES))
        x=self.d["exact"]
        self.assertEqual((x["log_rows"],x["seed_checkpoints"],x["state_fields"],x["signal_hashes"]),
                         (4096,72,648,1344))
        self.assertEqual(len(x["log_keys"]),17)
        for key in ("layout","pilot"):
            self.assertEqual(len(self.d[key]),4)
            self.assertTrue(all(self.d[key].values()))
        control=json.loads((view.ROOT/"data/fuse20/frozen-e12.json").read_bytes())
        self.assertEqual(self.d["control_sha"],control["trial"])

    def test_cost_and_qualification(self):
        for k,x in self.b.items():
            self.assertEqual(x["seed_ids"],list(range(968101,968109)))
            self.assertAlmostEqual(x["train"]+x["external_s"],x["accounted"])
            self.assertAlmostEqual(sum(c["loop_s"] for c in x["prefix"]),x["loop_s"])
            self.assertEqual(len(x["prefix"]),8)
            self.assertEqual(x["steps"],sum(c["steps"] for c in x["prefix"]))
            for c in x["prefix"]:
                h=c["lanes_high"]
                self.assertEqual(sum(h),2048)
                self.assertEqual(c["steps"],(8*2048+sum(i*n for i,n in enumerate(h)))*25600)
            self.assertEqual(sum(sum(c["lanes_high"][1:-1]) for c in x["prefix"]),x["mixed"])
            end=x["by_point"]["512"]
            self.assertEqual(sum(v["passed"] for v in x["final"].values()),end["passed"])
            self.assertEqual(sum(v["fall"] for v in x["final"].values()),end["fall"])
            for s,v in x["final"].items():
                ok=v["passed"]>=816 and min(v["straight"],v["lag30"],v["now"])>=256 and v["fall"]<=11
                self.assertEqual(int(s) in end["hits"],ok and not (v["nonfinite"] or v["joint_limit"]))
                hits=[u for u in range(64,513,64) if int(s) in x["by_point"][str(u)]["hits"]]
                n=next((u for u in hits if u-64 in hits),None)
                self.assertEqual(n,(x["first_pair"][s] or {}).get("confirm"))
            self.assertEqual(x["failed"]+len(x["arrivals_s"]),8)
            self.assertAlmostEqual(x["per_observed_h"],3600*x["confirmed"]/x["elapsed"])
            self.assertAlmostEqual(x["restricted_mean_s"],sum(min(self.d["common_window"],v)
                    for v in x["arrivals_s"]+[x["elapsed"]]*x["failed"])/8)

    def test_comparisons(self):
        a,b=self.b["gray"],self.b["joint"]
        self.assertEqual(a["mask"],b["mask"])
        self.assertEqual(a["final"],b["final"])
        for u in a["by_point"]:
            def scores(x):
                return {k:v for k,v in x["by_point"][u].items() if k!="ready_s"}
            self.assertEqual(scores(a),scores(b))
        self.assertEqual(view.stages(b),1383850)
        self.assertEqual(view.stages(self.b["period"]),1024000)
        for ref in ("fine","period","gray"):
            c=view.compare(self.b,"joint",ref)
            self.assertEqual(c["guard"],ref=="gray")
            self.assertLess(c["saving"],15)
        self.assertAlmostEqual(view.compare(self.b,"joint","gray")["saving"],3.06027004)
        self.assertEqual(view.interval([0]*8,960),[0,0,0])
        self.assertEqual(view.interval([-1,1],1),[0,-100,100])

    def test_document(self):
        self.assertEqual(view.OUT.read_text(encoding="utf8"),view.build(self.d))

    def test_first_block_necessary_conditions(self):
        passed=[]
        ref=self.b["fine"]
        for k,row in self.b.items():
            if k=="fine":continue
            final=row["by_point"]["512"]
            base=ref["by_point"]["512"]
            # Only check conditions necessary in this block. No second timing block yet.
            if (row["accounted"]<=.85*ref["accounted"] and row["confirmed"]>=ref["confirmed"]
                    and final["passed"]>=base["passed"]-.02*7680 and final["fall"]<=base["fall"]
                    and final["nonfinite"]==final["joint_limit"]==0):
                passed.append(k)
        self.assertEqual(passed,[])
        self.assertEqual(len(joint20.LONG),6)
        a,b=self.b["gray"],self.b["joint"]
        self.assertTrue(all(a["prefix"][5]["approx_end_epoch"]<v["start"]<v["end"]<a["train_finish"]
                            for v in self.d["probe_windows"].values()))
        self.assertTrue(all(v["end"]<b["train_start"] for v in self.d["probe_windows"].values()))
