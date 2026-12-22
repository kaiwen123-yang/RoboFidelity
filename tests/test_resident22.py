"""Small host-only regression checks. Device timing is a separate experiment."""
import json
import hashlib
from pathlib import Path
import random
import unittest
from robofidelity import resident22 as storage,exchange22 as plan,roster21

BASE=Path(__file__).resolve().parents[1]/"data"


class Resident(unittest.TestCase):
    def test_cpu_receipts(self):
        from tools import rf_exchange_audit as audit
        root=BASE/"study22"
        load=lambda n:json.loads((root/n).read_bytes())
        sha=lambda n:hashlib.sha256((root/n).read_bytes()).hexdigest()
        data=load("audit.json")
        end=load("complete.json")
        self.assertEqual(data["complete"],sha("complete.json"))
        self.assertEqual(sha("design.json"),end["plan"])
        self.assertEqual(sha("model.json"),load("design.json")["model"])
        manifest=load("index.json")
        local=load("readback.json")
        self.assertEqual(len(local),4)
        self.assertEqual(manifest["receipts"],end["receipts"])
        self.assertEqual({s:h for asset in local.values() for s,h in asset["receipts"].items()},end["receipts"])
        for name,r in local.items():
            for attr in ("sha256","id","bytes"):
                self.assertEqual(manifest["assets"][name][attr],r[attr])
        groups=[]
        for row in data["measurements"]:
            arms={k:dict(changed=v["changes"],passed=v["success"],falls=v["falls"],limits=v["limit"],
                         offered=0) for k,v in row["branches"].items()}
            groups.append(dict(seed=row["seed"],order=row["order"],arms=arms))
        reduced=plan.summary(groups)
        self.assertEqual(reduced["contrast"],end["summary"]["contrast"])
        for k,v in audit.evaluate(data["measurements"],reduced).items():self.assertEqual(data[k],v)
        self.assertFalse(data["gate"])

    def test_single_receipts(self):
        root=BASE/"study22"
        load=lambda n:json.loads((root/n).read_bytes())
        sha=lambda n:hashlib.sha256((root/n).read_bytes()).hexdigest()
        extra=load("single-receipt.json")
        for k in ("id","sha256"):self.assertEqual(extra[k],load("single-readback.json")[k])
        old=load("support.json")
        new=load("single.json")
        self.assertEqual(new["registration"],sha("single-plan.json"))
        self.assertEqual(len(new["hashes"]),8)
        self.assertEqual(len(extra["members"]),19)
        for k,v in new["hashes"].items():self.assertEqual(extra["members"]["cpu/"+k+".json"],v)
        for k in ["support.json","single.json"]:self.assertEqual(extra["members"]["results/"+k],sha(k))
        values=new["outcomes"]
        seen={str(r["seed"]):r["outcome"] for r in old["rows"] if r["baseline"]!=r["proposal"]}
        self.assertEqual(values.keys(),seen.keys())
        for s,v in seen.items():
            if v is not None:self.assertEqual(values[s],v)
        from statistics import mean
        tails=[plan.prior.label(v) for v in values.values()]
        self.assertEqual(list(map(mean,zip(*tails))),new["changed"]["means"])
        self.assertEqual(sum(all(a>0 and b<=0 for a,b in v) for v in values.values()),new["changed"]["unanimous"])

    def test_handoffs(self):
        data=json.loads((BASE/"study22/replay.json").read_bytes())
        for name,row in data["schedules"].items():
            orig=json.loads((BASE/"blend21"/(name+".json")).read_bytes())
            self.assertEqual(row["updates"],sum(orig["registered"].values()))
            p=roster21.Pool(roster21.requests(orig["first"],orig["scale"],orig["policy"]!="fifo"),
                            policy=orig["policy"])
            p.restore(orig["history"])
            self.assertTrue(p.complete())
            mapping=storage.replay(orig["history"])
            self.assertEqual(mapping["rows"],row["slot_map"])
            self.assertEqual(mapping["moves"],0)
            self.assertEqual(mapping["admissions"],4)
            for old,new,k in zip(orig["history"],mapping["rows"],row["high"],strict=True):
                self.assertEqual(set(old),set(new))
                self.assertEqual(k,sum(p.tasks[s].quota for s in new))

    def test_invalid(self):
        for args in (((1,2),(2,2)),((3,3),(3,4)),((),(1,))):
            with self.assertRaises(ValueError):storage.place(*args,capacity=2)
        for q in [[0],[True]*8,[1.]*8,[-1]*8,[513]*8]:
            with self.assertRaises(ValueError):storage.prefix(q)
        with self.assertRaises(ValueError):storage.addresses([0]*4096,[0]*7+[1])

    def test_partition(self):
        gen=random.Random(99652)
        for q in [[0]*8,[512]*8,[0,4,9,512,255,256,1,511]]:
            bits=[]
            for n in q:
                a=[0]*(512-n)+[1]*n
                gen.shuffle(a)
                bits+=a
            self.assertEqual(storage.addresses(bits,q),sorted(range(4096),key=lambda i:1-bits[i]))

    def test_arms(self):
        cfg=json.loads((BASE/"study22/design.json").read_bytes())
        self.assertEqual(cfg["tasks"],plan.cases())
        self.assertFalse(set(plan.DEV)&set(plan.HOLD))
        self.assertEqual(len(cfg["tasks"]),240)
        self.assertEqual(len(plan.HOLD),12)
        self.assertFalse(set(plan.ORDERS)&set(plan.prior.ORDERS))
        self.assertIsNone(cfg["deadline"])

    def test_reversal(self):
        rows=[]
        for seed in plan.HOLD:
            for o in plan.ORDERS:
                arms={m:dict(changed=0,offered=0,passed=15,falls=3,limits=0) for m in plan.ARMS}
                arms["exchange"].update(passed=16,falls=2)
                rows.append(dict(seed=seed,order=o,arms=arms))
        key="exchange_random"
        self.assertTrue(plan.summary(rows)["contrast"][key]["consistent"])
        for r in rows:
            if r["order"]==plan.ORDERS[-1]:r["arms"]["exchange"]["falls"]=4
        self.assertFalse(plan.summary(rows)["contrast"][key]["consistent"])
