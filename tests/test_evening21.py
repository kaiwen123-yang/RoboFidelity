"""Recheck stored control counts, frozen inputs, and exploratory seed sensitivity."""
from pathlib import Path
import hashlib
import json
import unittest
from statistics import mean
from tools import rf_evening_report as view
from robofidelity.impact21 import groups,key,ARMS

ROOT=Path(__file__).resolve().parents[1]
CPU=json.loads(view.CPU.read_bytes())
GPU=json.loads(view.GPU.read_bytes())


def sha(path):
    return hashlib.sha256((ROOT/"data"/path).read_bytes()).hexdigest()


class Closure(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(CPU["plan"],sha("impact21/cpu-plan.json"))
        self.assertEqual([x["key"] for x in CPU["groups"]],[key(*g) for g in groups()])
        self.assertEqual(len({x["asset"][0] for x in CPU["groups"]}),24)
        for g in CPU["groups"]:
            self.assertEqual(set(g["arms"]),set(ARMS))
            for a,r in g["arms"].items():
                self.assertEqual(r["steps"],1024000-50*(a=="minus"))
                for panel,n in (("small",15),("final",30)):
                    t=r[panel]
                    self.assertEqual(len(t["failure"]),7)
                    self.assertEqual(sum(t["failure"])+t["pass_count"],n)
                    self.assertTrue(0<=t["fall"]<=n*6//5)
        old=json.loads((ROOT/"data/impact21/parent320.json").read_bytes())
        for a,b in zip(old["groups"],CPU["groups"][:8],strict=True):
            self.assertEqual(a["sha"],b["sha"])

    def test_pairing(self):
        rows=CPU["groups"]
        for k,v in CPU["aggregate"].items():
            a,b=k.split("_")
            for j,panel in enumerate(("small","final")):
                for label,name in (("passed_mean","pass_count"),("fall_mean","fall")):
                    dx=[t["arms"][a][panel][name]-t["arms"][b][panel][name] for t in rows]
                    self.assertAlmostEqual(mean(dx),v[label][j])
            x=view.contrast(rows,a,b,"pass_count")
            self.assertEqual([sum(d>0 for d in x),x.count(0),sum(d<0 for d in x)],
                             [v["positive"],v["ties"],v["negative"]])
        for k in ("best","last","event","random"):
            for i,f in enumerate(("pass_count","fall","limits")):
                self.assertAlmostEqual(mean(view.contrast(rows,k,"minus",f)),CPU["cross"]["means"][k][i])
        unique=0
        signs={"passed":[],"fall":[]}
        for seed in range(8445,8449):
            for age in (128,320,448):
                a,b=[x for x in rows if x["seed"]==seed and x["parent"]==age]
                self.assertEqual(a["choices"],b["choices"])
                for world in set(a["choices"].values()):
                    ks=[k for k,v in a["choices"].items() if v==world]
                    unique+=1
                    for field,k in (("pass_count","passed"),("fall","fall")):
                        diff=view.contrast([a,b],ks[0],"minus",field)
                        self.assertTrue(all(view.contrast([a,b],m,"minus",field)==diff for m in ks))
                        signs[k].append(diff[0]*diff[1])
        self.assertEqual(unique,CPU["cross"]["unique"])
        for k,v in signs.items():
            self.assertEqual(CPU["cross"]["signs"][k],dict(same_nonzero=sum(y>0 for y in v),
                             opposite=sum(y<0 for y in v),either_zero=v.count(0)))

    def test_controls(self):
        rows=GPU["rows"]
        old=json.loads((ROOT/"data/joint20/dec21-clock2.json").read_bytes())
        self.assertEqual(len(rows),9)
        for k,r in rows.items():
            if k in old["rows"] and "sha" in old["rows"][k]:
                self.assertEqual(r["sha"],old["rows"][k]["sha"])
            self.assertEqual(8,len(r["by_point"]))
            self.assertAlmostEqual(r["train"]+r["external_s"],r["accounted"])
            self.assertEqual(25600*(512*32*8+sum(r["high"])),r["world_steps"])
            seen=set()
            prev=set()
            hits=[]
            for u in range(64,513,64):
                d=r["by_point"][str(u)]
                self.assertEqual(7680,sum(d[i] for i in ("passed","before","settle","restart","exchange","unfinished")))
                now=set(d["hits"])
                new=(prev&now)-seen
                hits.extend([d["ready_s"]]*len(new))
                seen.update(new)
                prev=now
            self.assertEqual(sorted(hits),r["arrivals_s"])
            self.assertEqual(len(seen),r["confirmed"])
            self.assertEqual(len(prev),r["end_hits"])
            for seed,y in r["final"].items():
                passed=y["passed"]>=816 and min(y[t] for t in ("now","straight","lag30"))>=256 and y["fall"]<=11
                self.assertEqual(passed and not(y["joint_limit"] or y["nonfinite"]),int(seed) in prev)
        for m,counts in [("clock",(3,7)),("period",(5,10)),("protected",(3,2))]:
            row=view.pool(rows,m)
            self.assertEqual((row["confirmed"],row["final"]),counts)
        p=GPU["prefix"]
        self.assertEqual(p["updates"],512)
        self.assertNotIn("confirmed",p)
        self.assertEqual(p["mixed"],sum(p["hist"][1:8]))
        self.assertEqual(p["minimum"]["32"]["mixed"],sum(c["min32"] for c in p["parts"]))

    def test_display(self):
        self.assertEqual(view.PAGE.read_bytes(),view.render().encode())
        self.assertEqual(view.render().count("<section"),12)
        self.assertEqual(view.resample(CPU["groups"],"best","random","pass_count")[1],-2)
