"""Small host-only regression checks. Device timing is a separate experiment."""
import json
from pathlib import Path
import random
import unittest
from robofidelity import resident22 as storage,exchange22 as plan,roster21

BASE=Path(__file__).resolve().parents[1]/"data"


class Resident(unittest.TestCase):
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
