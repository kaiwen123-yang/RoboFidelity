import collections
from pathlib import Path
import unittest

from tools import rf_fleet26 as f


def simulate(layout):
    q=f.requests(1)[:12]
    slots=[None]*(1 if layout=="independent" else 3)
    active,empty,rounds,admit=0,0,0,[]
    for tick in range(150):
        for i,r in f.ready(q,"g1",tick,slots,layout):
            assert r["arrival"]<=tick and r in q and slots[i] is None
            slots[i]=r["updates"]
            q.remove(r)
            admit.append(r["seed"])
        if any(slots):
            rounds+=1
            active+=sum(z is not None for z in slots)
            empty+=slots.count(None)
        slots=[z-1 if z and z>1 else None for z in slots]
        if not q and not any(slots):
            break
    return rounds,active,empty,admit


class Fleet(unittest.TestCase):
    def test_scope(self):
        d=f.design({})
        self.assertEqual(collections.Counter(j["kind"] for j in d.values()),
                         {"fleet":10,"native":40,"contrast":2})
        for b in (1,2):
            cohort=[
                v for v in d.values() if v["kind"]=="fleet" and v["block"]==b]
            self.assertTrue(all(j["requests"]==f.requests(b) for j in cohort))
            self.assertEqual([j["layout"] for j in cohort],list(f.LAYOUTS if b==1 else f.LAYOUTS[::-1]))
            self.assertEqual(len({x["seed"] for x in f.requests(b)}),24)
            self.assertEqual(len({x["parent"] for x in f.requests(b)}),24)
        seen=set()
        for name,job in d.items():
            self.assertTrue(set(job.get("needs",[]))<=seen)
            seen.add(name)
        self.assertEqual(len(d["compare-1"]["needs"]),25)

    def test_comparable_load(self):
        for m,work in zip(f.LAYOUTS,[(110,0),(58,64),(44,22),(46,28),(38,4)],strict=True):
            ticks,active,empty,admitted=simulate(m)
            self.assertEqual((ticks,empty),work)
            self.assertEqual(active,sum(f.WORK))
            self.assertEqual(len(set(admitted)),12)

    def test_no_foreknowledge(self):
        q=f.requests(2)
        chosen=f.ready(q,"panda",0,[None]*3,"both")
        self.assertTrue(all(x["robot"]=="panda" and x["arrival"]==0 for _,x in chosen))
        self.assertEqual(f.ready(q,"g1",0,[None,123,None],"sort"),[])
        self.assertEqual(len(f.ready(q,"g1",0,[None,123,None],"refill")),2)
