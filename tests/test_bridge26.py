from pathlib import Path
import unittest
from unittest.mock import patch
import itertools
from tools import rf_bridge26 as bridge
from tools import rf_engine26
from robofidelity.checked26 import collision_pairs
from tools.rf_route22 import STATE,MASK

ROOT=Path(__file__).resolve().parents[1]


class Bridge(unittest.TestCase):
    def test_pairs(self):
        links=[0]*7+[3*leg+k for leg in range(4) for k in (1,2,3,3,3)]+[3,6,9,12]
        legal=collision_pairs(links)
        ring=[tuple(sorted((g,(g+k)%31))) for g in range(31) for k in range(1,16)]
        self.assertEqual(len(ring),len(set(ring)))
        self.assertEqual(set(ring),set(itertools.combinations(range(31),2)))
        self.assertEqual(len(legal),372)
        self.assertNotIn((7,8),legal)
        self.assertNotIn((8,27),legal) # foot welded to calf, parent is the same leg's thigh
        self.assertIn((8,28),legal)
        self.assertIn((26,27),legal)

    def test_tasks(self):
        with patch.object(rf_engine26,"sha",side_effect=[STATE,MASK]):
            old=rf_engine26.jobs(ROOT)
        def manifest(path):
            if path.name=="plan.json":
                return dict(jobs=old)
            return dict(eligible=True,plan=bridge.VALUE)
        with patch.object(bridge,"sha",side_effect=[bridge.ENGINE,bridge.VALUE,"fit04","fit10"]), \
             patch.object(bridge,"read",manifest):
            jobs=bridge.jobs(ROOT)
        self.assertEqual(len(jobs),45)
        self.assertEqual(sum(j["kind"]=="repair" for j in jobs.values()),4)
        ready=set()
        for k,j in jobs.items():
            self.assertTrue(set(j.get("needs",[]))<=ready)
            ready.add(k)
            if j["kind"]=="closed":
                self.assertEqual(len(j["seeds"]),24)
                self.assertEqual(len(j["needs"]),int(j["method"]!="official"))
            if j["kind"]=="identity":
                ref=jobs[j["needs"][0]]
                self.assertEqual(ref["seeds"][:8],j["seeds"])
            if j["kind"]=="repair":
                self.assertEqual(len(j["seeds"]),16)
        for b in (1,2):
            group=[j for j in jobs.values() if j.get("block")==b and j["kind"]=="closed"]
            self.assertEqual(len(group),16)

    def test_boundaries(self):
        from tools import rf_graph26 as g
        src=(ROOT/"tools/rf_graph26.py").read_text(encoding="utf8")
        self.assertIn("p.s==16",src)
        self.assertIn("p.learn=two_tiles(p)",src)
        self.assertEqual(g.mismatch([{"identities":{"1":{"x":"1"}}}],[{"identities":{"1":{"x":"2"}}}])["unequal"],1)
        audit=(ROOT/"robofidelity/guard26.cu").read_text(encoding="utf8")
        self.assertIn("t>=10*sub[i]",audit)
        self.assertIn("atomicOr(flags+i,any)",audit)
