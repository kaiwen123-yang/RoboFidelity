import unittest
from collections import Counter
from tools import rf_exam28 as exam, rf_cause28 as cause


class Wave(unittest.TestCase):
    def test_clock(self):
        p=cause.design()
        self.assertTrue(all(j["cpu"] for j in p.values()))
        arms=Counter(j["arm"] for j in p.values() if j["kind"]=="run")
        self.assertEqual(arms,dict.fromkeys(cause.ARMS,192))
        self.assertFalse(set(cause.SEEDS)&set(cause.h.TRAIN))
        self.assertEqual(len(cause.SEEDS),24)
        for k,j in p.items():
            if j["kind"]=="pair":
                self.assertEqual({p[q]["arm"] for q in j["needs"]},set(cause.ARMS))
                self.assertEqual(len({(p[q]["seed"],p[q]["age"],p[q]["order"]) for q in j["needs"]}),1)
            if j["kind"]=="run":
                self.assertEqual(j["python"]=="py42",j["arm"]=="v42")
                self.assertLessEqual(j["updates"]+j["age"],512)
        self.assertEqual(p["report"]["after"],list(p)[:-1])

    def test_public_exam(self):
        p=exam.design()
        self.assertEqual(Counter(v.get("mode","") for v in p.values()),{"group":40,"full":10,"":2})
        old=[dict(seed=i,update=320,panel=q,warning=False) for q in range(3) for i in range(24)]
        self.assertTrue(exam.compare(old,old)["eligible"])
        new=[dict(x) for x in old]
        new[1]["warning"]=True
        self.assertEqual(exam.compare(old,new)["matched"],71)
        self.assertFalse(exam.compare(old,new)["eligible"])
        with self.assertRaises(ValueError):
            exam.compare(old,old[::-1])

    def test_causal_and_hand_dependencies(self):
        from tools import rf_multi28 as multi
        for plan in (multi.design(),cause.design(),exam.design()):
            seen=set()
            for k,j in plan.items():
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=seen)
                seen.add(k)
        p=multi.design()
        self.assertEqual(Counter(v["kind"] for v in p.values()),
                         dict(cross=48, hand=384, judge=384, pair=48, summary=4))
        self.assertEqual(len(set(multi.PARENTS.values())),2)
        self.assertEqual(sum(j["kind"]=="hand" for j in list(p.values())[:6]),4)

    def test_keep_incomplete(self):
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as base:
            root=Path(base)
            cause.write(root/"state/a.json",{"state":"failed"})
            out=cause.aggregate(root,dict(after=["a"],kind="report"))
            self.assertFalse(out["eligible"])
            self.assertEqual(out["missing"],["a"])
