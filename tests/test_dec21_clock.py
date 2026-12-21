"""Offline checks for the Go2 long-run split counts and individual E12 decisions."""
from itertools import combinations,product
import hashlib
import json
from pathlib import Path
import unittest
from tools.rf_dec21_clock import bounds,service,PREFIX

BASE=Path(__file__).resolve().parents[1]/"data"
DATA=json.loads((BASE/"joint20/dec21-clock2.json").read_bytes())
ROWS=DATA["rows"]


class LongClockTests(unittest.TestCase):
    def test_offline_view(self):
        from tools.rf_dec21_clock_view import render,TARGET
        page=render()
        self.assertEqual(TARGET.read_bytes(),page.encode())
        self.assertEqual(page.count("<details"),8)
        self.assertEqual(page.count("</table>"),7)

    def test_relaxation(self):
        # Enumerate every way to place three private integer budgets in three actions.
        for q in product(range(4),repeat=3):
            combinations_by_lane=[list(combinations(range(3),v)) for v in q]
            samples=[]
            for positions in product(*combinations_by_lane):
                rows=[[int(i in where) for where in positions] for i in range(3)]
                samples.append(bounds(rows,1))
            self.assertEqual(bounds(rows,3),{k:min(v[k] for v in samples) for k in ("mixed","serial")})
        with self.assertRaises(ValueError):bounds([[1]*8]*3,2)
        with self.assertRaises(ValueError):service([[1]*7+[2]]*2048)

    def test_bindings(self):
        first=json.loads((BASE/"joint20/dec21-first-block.json").read_bytes())
        for k,h in DATA["plans"].items():
            self.assertEqual(hashlib.sha256((BASE/k/"plan.json").read_bytes()).hexdigest(),h)
        self.assertEqual(DATA["frozen_policy_control"],hashlib.sha256((BASE/"cost21/control.json").read_bytes()).hexdigest())
        self.assertEqual(DATA["exact"],first["exact"])
        for name,r in first["block1"].items():
            for k in ("sha","mask","train","external_s","elapsed","arrivals_s","final"):
                self.assertEqual(ROWS["f1-"+name][k],r[k])
        self.assertEqual(ROWS["f2-protected"]["updates"],PREFIX)
        self.assertNotIn("confirmed",ROWS["f2-protected"])

    def test_counts(self):
        for name,r in ROWS.items():
            ticks=32*r["updates"]
            low,*middle,high=r["hist"]
            self.assertEqual(sum(r["hist"]),ticks)
            self.assertEqual(sum(middle),r["mixed"])
            self.assertEqual(50*low+150*sum(middle)+100*high,r["serial"])
            self.assertEqual(sum(i*v for i,v in enumerate(r["hist"])),sum(r["high"]))
            self.assertEqual(r["world_steps"],25600*(8*ticks+sum(r["high"])))
            self.assertEqual([sum(t) for t in zip(*(p["high"] for p in r["parts"]))],r["high"])
            self.assertEqual(sum(t["mixed"] for t in r["parts"]),r["mixed"])
            self.assertEqual(sum(t["serial"] for t in r["parts"]),r["serial"])
            self.assertEqual(sum(t["min32"] for t in r["parts"]),r["minimum"]["32"]["mixed"])
            for k in ("mixed","serial"):
                values=[r["minimum"][str(i)][k] for i in (1,4,16,32,128,2048)]
                self.assertEqual(values,sorted(values,reverse=True))
                self.assertEqual(values[0],r[k])

    def test_control(self):
        for name,r in ROWS.items():
            if r["updates"]!=512:continue
            seen=set()
            before=set()
            confirmed=[]
            for u in range(64,513,64):
                values=r["passes"][str(u)]
                point=r["by_point"][str(u)]
                self.assertEqual(point["passed"],sum(x[0] for x in values.values()))
                self.assertEqual(point["fall"],sum(x[1] for x in values.values()))
                self.assertEqual(sum(point[k] for k in ("passed","unfinished","before","settle","restart","exchange")),7680)
                now={int(k) for k,x in values.items() if x[2]}
                self.assertEqual(now,set(point["hits"]))
                new=(now&before)-seen
                confirmed.extend([point["ready_s"]]*len(new))
                seen.update(new)
                before=now
            self.assertEqual(sorted(confirmed),r["arrivals_s"])
            self.assertEqual(len(seen),r["confirmed"])
            self.assertEqual(len(before),r["end_hits"])
            for s,v in r["final"].items():
                ok=(v["passed"]>=816 and min(v[k] for k in ("now","straight","lag30"))>=256
                    and v["fall"]<=11 and not v["nonfinite"] and not v["joint_limit"])
                self.assertEqual(r["passes"]["512"][s],[v["passed"],v["fall"],ok])
