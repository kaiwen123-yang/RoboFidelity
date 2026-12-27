"""The E12 clock is the start of each decision, and independent actors never share state."""
import unittest
from pathlib import Path
from tools import rf_headroom27 as h
from robofidelity import prefix27 as p

ROOT=Path(__file__).resolve().parents[1]


class Paired(unittest.TestCase):
    def test_unchanged_protocol(self):
        base=ROOT/"data/review27"
        d=h.read(base/"paired.json")
        frozen=h.read(base/"overnight.json")["long"]["arms"]
        self.assertEqual(d["input"],h.sha(base/"overnight.json"))
        self.assertEqual(d["checks"]["queries"],589824)
        self.assertEqual(d["checks"]["mismatches"],0)
        self.assertIsNone(d["first_difference"])
        for step in range(64,513,64):
            m=d["pairing"][str(step)]
            grid=m["matrix"]
            self.assertEqual(len(grid),8)
            self.assertEqual(sum(map(sum,grid)),46080)
            self.assertEqual(grid[-1][:7],m["lost"])
            self.assertEqual([x[7] for x in grid[:-1]],m["gained"])
            self.assertEqual(m["delta"],sum(m["gained"])-sum(m["lost"]))
            self.assertEqual(sum(m["termination"]["lost"].values()),m["lost"][0])
            self.assertEqual(sum(m["termination"]["gained"].values()),m["gained"][0])
            self.assertTrue(all(sum(z.values())==48*3*64 for z in m["groups"].values()))
        m=d["pairing"]["512"]
        self.assertEqual(m["lost"],[2978,1566,2121,132,0,0,0])
        self.assertEqual(m["gained"],[1199,313,1218,325,15,7,87])
        grid=m["matrix"]
        self.assertEqual([sum(col)-sum(row) for col,row in zip(zip(*grid),grid)],
                         [2152,1387,297,-273,-16,-12,98,-3633])
        self.assertEqual(len(m["by_seed"]),48)
        for seed,(both,lost,gained,neither) in m["by_seed"].items():
            b=(int(seed)-2319001)//24+1
            self.assertEqual(both+lost,frozen[f"graph-{b}-2"]["per_seed"][seed][0])
            self.assertEqual(both+gained,frozen[f"graph-{b}-4"]["per_seed"][seed][0])
            self.assertEqual(both+lost+gained+neither,960)
        for arm,x in frozen.items():
            z=d["clock"][arm]
            self.assertEqual(z["confirmed"],len(x["confirmations"]))
            times=sorted(t for u,t in x["confirmations"].values())
            self.assertEqual(z["t6"],times[5] if len(times)>=6 else None)
            if len(times)>=6:
                self.assertAlmostEqual(z["t6"],sum(z[k] for k in
                    ("rollout","train_other","exam_loop","exam_other","idle")),places=6)
        self.assertIsNone(d["clock"]["graph-1-4"]["t6"])

    def test_exclusion_is_in_order(self):
        b="ff"*40
        z=dict(first=[600]*384,reason=[0]*384,counts={},exchange=[1]*320,strict=320,
               mask={k:b for k in ("full","before","speed","dense_settled","progress","position_ok","exchange_joint")})
        for k in z["mask"]:
            z["counts"][k]=320
        self.assertEqual(h.breakdown(z),[7]*320)
        z["first"][64]=300
        z["reason"][64]=1
        z["strict"]=319
        for k in z["mask"]:
            z["mask"][k]="fe"+b[2:]
            z["counts"][k]=319
        self.assertEqual(h.breakdown(z)[0],0)
        z["exchange"][1]=0
        with self.assertRaisesRegex(ValueError,"strict mask"):
            h.breakdown(z)

    def test_closed_and_open_intervals(self):
        a,r=p.interval(64)
        self.assertEqual([h.stage(64,t) for t in (a-1,a,r,r+50,r+75)],list(h.CLOCK))
        left=dict(first=[17],reason=[1])
        right=dict(first=[600],reason=[0])
        self.assertTrue(h.identical_until(left,right,0,17))
        self.assertFalse(h.identical_until(left,right,0,18))
        with self.assertRaises(ValueError):
            h.envelope(70,40,30,40,45)
        d=h.envelope(100,50,25,40,55)
        self.assertAlmostEqual(d["rollout_only_ceiling"],2)
        self.assertAlmostEqual(d["rollout_fraction_needed_for_15pct"],.30)

    def test_separation(self):
        frozen=h.read(ROOT/"data/review27/paired.json")
        work=[]
        for mode in ("full","head","group","exact"):
            calc=p.budget(mode)
            self.assertEqual(frozen["scenarios"][mode],calc)
            work.append(calc["work"])
        self.assertEqual(work,[16588800,13178880,10997760,10592640])
        for mode in p.MODES:
            for x in p.plan(mode,2):
                for k in range(3*p.N*2):
                    flat=x.pick[x.expand[k]]
                    self.assertEqual(flat%(p.N*2),k%(p.N*2))
                    label=k//(p.N*2)
                    if flat!=k:
                        a,b=p.fork(k%p.N,"exact")
                        self.assertLessEqual(x.end, a if flat<2*p.N else b)
                        self.assertNotEqual(label,0)
        with self.assertRaises(ValueError):
            p.plan("illegal")
