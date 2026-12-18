"""Offline checks for the per-world interventions. No assets or simulator needed."""
import json
from pathlib import Path
import unittest
from tools import rf_world_state as st

ROOT=st.ROOT
BASE=ROOT/"data/worlds"
try:
    import torch as t
    from tools import rf_world_rank as rank
except ImportError:
    t=None


class Design(unittest.TestCase):
    def test_inputs(self):
        p=st.load(BASE/"design.json")
        self.assertEqual(p["checkpoint_source"],st.digest(ROOT/"data/six/training/high-512.json"))
        for k,v in p["inputs"].items():
            self.assertEqual(st.digest(ROOT/k),v)
        self.assertTrue(set(p["dev"]).isdisjoint(p["test"]))
        self.assertEqual(p["dev"]+p["test"],list(st.SEEDS))
        self.assertEqual(p["worlds"],16)
        self.assertEqual(p["selected"],4)
        self.assertEqual(p["starts"],list(st.STARTS))
        for k,(steps,tol) in st.PHYSICS.items():
            self.assertEqual(p["physics"][k],[steps,tol])
        trial=st.load(BASE/"checks/8441-64-0.json")
        self.assertEqual(trial["design"],st.digest(BASE/"design.json"))
        self.assertTrue(trial["trial"])
        self.assertEqual(trial["warnings"],0)
        self.assertEqual(trial["parent_repeats"],64)

    def test_identity(self):
        ids={st.key(s,u,p) for s in st.SEEDS for u in st.UPDATES for p in (0,1)}
        self.assertEqual(len(ids),64)
        self.assertEqual(len(ids)*st.N*32*len(st.STARTS),163840)

    def test_observed_signal_counts(self):
        data=st.load(BASE/"signals.json")["records"]
        for tag in ("development","test"):
            r=data[tag]
            self.assertEqual(r["decisions"],81920)
            self.assertEqual(r["repeats"],10240)
            for k in ("L","N"):
                self.assertEqual(sum(r[k+"_switch_"+p] for p in ("improved","worsened","uncertain")),
                                 r[k+"-H_swap"])
                self.assertLessEqual(r[k+"-H_td2_on_swap"],r[k+"-H_td2"])
        self.assertEqual(data["test"]["L-H_swap"],235)
        self.assertEqual(data["test"]["N-H_swap"],26)

    def test_held_out_terminal_case(self):
        root=BASE/"boundary"
        zoom=st.load(root/"zoom.json")
        self.assertEqual(zoom["source"],st.digest(ROOT/"tools/rf_world_zoom.py"))
        diff=[]
        for arm,count in (("fixed",29),("stock",2)):
            events=0
            for panel in (0,1):
                orig=st.load(root/f"{arm}-{panel}.json")
                self.assertEqual(orig["source"],st.digest(ROOT/"tools/rf_world_limit.py"))
                self.assertEqual(len(orig["rows"]),512)
                events+=sum(w is not None for w in orig["first"])
                diff.extend(v["parent"] for v in orig["rows"] if len({x["term"] for x in v["arms"].values()})>1)
            self.assertEqual(events,count)
        self.assertEqual(diff,[zoom["parent"]])
        self.assertEqual(len(zoom["rows"]),20)
        for row in zoom["rows"]:
            self.assertEqual(row["flag"],int(row["up"]<.36))
            if row["step_ms"]<=.05:
                self.assertEqual((row["flag"],row["following_flag"]),(0,1))

    def test_balanced_design_and_held_out_records(self):
        for name,n in (("states",64),("swaps",64),("results",32),("paths",32)):
            data=st.load(BASE/(name+".json"))
            self.assertEqual(data["failed"],[])
            self.assertEqual(len(data["records"]),n)
            self.assertEqual(set(data["records"]),{st.key(s,u,p) for p in (0,1) for u in st.UPDATES
                                                  for s in (st.SEEDS if n==64 else st.TEST)})
        model=st.load(BASE/"models/signed.json")
        self.assertEqual(model["source"],st.digest(ROOT/"tools/rf_world_rank.py"))
        self.assertEqual(model["inputs"],st.digest(BASE/"design.json"))
        self.assertEqual(set(model["receipts"]),{st.key(s,u,p) for p in (0,1) for u in st.UPDATES
                                               for s in st.DEV})
        swap=st.load(BASE/"swaps.json")["records"]
        self.assertTrue(all(h==swap[k] for k,h in model["receipts"].items()))
        for x in model["models"].values():
            self.assertEqual((x["exchange_examples"],x["td_examples"]),(5120,81920))

    def test_summary_denominators(self):
        report=st.load(BASE/"summary.json")
        loc=st.load(BASE/"locations.json")
        signals=st.load(BASE/"signals.json")["records"]["test"]
        for k,x in report["axes"].items():
            self.assertEqual((x["windows"],x["closed_windows"]),(160,80))
            self.assertEqual(sum(x["swaps"][n] for n in ("improve","worse","negligible")),5120)
            gate=loc["axes"][k]["pre_action_gate"]
            self.assertEqual((gate["actions"],gate["opportunities"],gate["missed"]),(81920,6264,0))
            self.assertEqual(gate["differing"],signals[k+"-H_swap"])
            self.assertEqual(sum(loc["axes"][k]["eligible"].values()),gate["differing"])
            for m,z in loc["axes"][k]["selected"].items():
                self.assertTrue(all(v<=loc["axes"][k]["eligible"][f] for f,v in z.items()))
            self.assertEqual(x["effects"]["original"]["metrics"]["high"]["delta_pct"]["maximum"],0)
            self.assertEqual(set(x["swaps"]["accuracy"]["signed"]["by_seed"]),set(map(str,st.TEST)))


@unittest.skipUnless(t is not None,"Torch unavailable")
class Quotas(unittest.TestCase):
    def test_equal_mask(self):
        m=rank.mask(t.zeros(32,16))
        self.assertTrue(m[:,:4].all() and not m[:,4:].any())
        self.assertTrue((rank.random_mask(8445,64,1,64,0).sum(1)==4).all())
        src=(t.zeros(32,16,5),t.zeros(32,16,6),t.zeros(32,16,dtype=t.bool))
        hi=tuple(t.ones_like(x) for x in src)
        p,l,d=rank.mix(src,hi,m)
        self.assertEqual((int(p.sum()),int(l.sum()),int(d.sum())),(640,768,128))
        m[0,0]=False
        with self.assertRaises(ValueError):
            rank.mix(src,hi,m)

    def test_predecision_only(self):
        with self.assertRaises(ValueError):
            rank.features({"H_force":t.zeros(1)},None)

    def test_cut_at_terminal(self):
        x=t.zeros(32,16,5)
        x[2,:,0]=1
        d=t.zeros(32,16,dtype=t.bool)
        d[1,0]=True
        y,*_=rank.pr.advantages(dict(old=t.zeros(32,16)),(x,t.zeros(32,16,6),d))
        self.assertEqual(float(y[0]),0)
        self.assertGreater(float(y[1]),0)


if __name__=="__main__":
    unittest.main()
