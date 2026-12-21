"""Offline reference, admission and identity checks for D54 batch eight."""
import hashlib
import json
from pathlib import Path
from statistics import median
import unittest
from robofidelity import order21 as orders,blend_plan as plan,roster21


ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/blend21"


def read(key):
    return json.loads((DATA/(key+".json")).read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestBlend(unittest.TestCase):
    def test_inputs(self):
        a,b=read("plan"),read("cpu-plan")
        self.assertEqual(a["cpu"],digest(DATA/"cpu-plan.json"))
        self.assertEqual(b["bank"],digest(DATA/"design.json"))
        self.assertEqual(b["parents"],digest(DATA/"collect.json"))
        self.assertEqual(len(read("collect")["records"]),24)
        for reg in (a,b):
            self.assertIsNone(reg["deadline"])
            for k,h in reg["pins"].items():self.assertEqual(digest(ROOT/k),h,k)
        for k,h in a["evidence"].items():self.assertEqual(digest(DATA/(k+".json")),h,k)
        self.assertEqual(orders.cases(),b["tasks"])
        self.assertEqual(len(b["tasks"]),672)
        self.assertEqual(plan.pilot(),a["pilot"])
        self.assertEqual(plan.screen(),a["screen"])
        self.assertEqual(list(plan.screen()),a["sequence"])
        self.assertEqual(len(a["sequence"]),72)
        self.assertEqual([k[3:] for k in a["sequence"][:36]],[k[3:] for k in a["sequence"][36:][::-1]])
        self.assertEqual(set(orders.SEEDS),set(orders.DEV)|set(orders.HOLD))
        self.assertFalse(set(orders.DEV)&set(orders.HOLD))

    def test_masks_and_receipts(self):
        t=read("trace")
        self.assertEqual(t["binary"],read("plan")["binary"])
        self.assertEqual(len(t["rows"]),32)
        self.assertEqual({x["width"] for x in t["checks"]},{x["k"] for x in t["rows"]})
        self.assertEqual(len(t["checks"]),10)
        for phase in ("early","late","private","mixed","all"):
            rows=[x for x in t["rows"] if phase in (x["phase"],"all") or phase=="mixed" and 0<x["k"]<4096]
            for name in t["paths"]:
                v=t["summary"][phase][name]
                pairs=[(x["ms"][name],x["ms"]["reference"]) for x in rows]
                self.assertEqual((len(pairs),sum(a<b for a,b in pairs)),(v["n"],v["wins"]))
                self.assertAlmostEqual(100*(1-median(a/b for a,b in pairs)),v["median_pct"])
                self.assertAlmostEqual(100*(1-sum(a for a,b in pairs)/sum(b for a,b in pairs)),v["pooled_pct"])
        p=read("pilot-audit")
        self.assertEqual(set(p["proofs"]),set(plan.pilot())-{"pilot-olddual"})
        self.assertTrue(all(y["exact"] for y in p["proofs"].values()))
        self.assertEqual(len({y["mask"] for y in p["rows"].values()}),1)
        for k,row in p["rows"].items():
            self.assertEqual(row["steps"],16384000)
            self.assertEqual(row["reads"],64 if k=="pilot-olddual" else 48)
        dry=read("dry")
        self.assertEqual(dry["source"],digest(ROOT/"tools/rf_blend_dry.py"))
        self.assertEqual(dry["plan"],digest(DATA/"plan.json"))
        self.assertEqual(set(dry["rows"]),set(plan.screen()))
        for k,r in dry["rows"].items():
            if "_" in k:self.assertEqual(r["masks"],dry["rows"][k.split("_")[0]]["masks"])

    def test_admissions(self):
        for scale in (1,4):
            for mode in ("fifo","rotate","group"):
                tasks=roster21.requests(0,scale,mode!="fifo")
                p=roster21.Pool(tasks,policy=mode)
                while not p.complete():
                    req=p.admit()
                    self.assertEqual(len(set(req)),8)
                    self.assertTrue(all(tasks[k].arrival<=len(p.history) for k in req))
                    p.commit(req)
                self.assertEqual(len(p.history),3*scale)
                restored=roster21.Pool(tasks,policy=mode)
                restored.restore(p.history[:scale])
                self.assertEqual(restored.admit(),p.history[scale])
                with self.assertRaises(ValueError):restored.commit([1]*8)
        a=roster21.Request(1,2,128,0)
        b=roster21.Request(2,2,128,0,"other-model")
        self.assertEqual(roster21.Pool([a,b]).admit(),[1])
        with self.assertRaises(ValueError):roster21.Pool([a,a])

    def test_archived_migration(self):
        report=read("pool-audit")
        self.assertTrue(report["exact"])
        self.assertNotEqual(report["resume"]["pid"],report["processes"][-1])
        self.assertEqual((report["identities"],report["updates"],report["decisions"]),(12,24,393216))
        self.assertEqual((len(report["fields"]),len(report["logs"])),(25,17))
        self.assertEqual(len(report["resume"]["retained"]),6)
        for key,h in report["files"].items():self.assertEqual(digest(DATA/(key+".json")),h)
        d=[read(k) for k in ("pool-ref","pool-flow","pool-resume")]
        self.assertNotEqual(d[0]["history"],d[1]["history"])
        self.assertEqual(d[1]["history"],d[2]["history"])
        for item in d:
            self.assertEqual(d[0]["records"],item["records"])
            for seed,rows in item["records"].items():
                for u,row in enumerate(rows,1):
                    self.assertEqual((row["seed"],row["update"]),(int(seed),u))
                    self.assertEqual(row["fields"]["physics_steps"],u*32*50*(512+row["quota"]))

    def test_lower_tail(self):
        self.assertEqual(orders.label([(1,-4),(3,0),(-5,2),(5,-2)]),[1,-2,-1,1])
        data=[]
        for s in orders.HOLD:
            base={a:[[1,3,0] for _ in orders.ORDERS] for a in orders.arms(s)}
            base["stable32"]=[[2,2,0] for _ in orders.ORDERS]
            data.append(dict(seed=s,arms=base))
        self.assertTrue(orders.stats(data)["stable32_random"]["consistent"])
        data[0]["arms"]["stable32"][0][1]=30
        self.assertFalse(orders.stats(data)["stable32_random"]["consistent"])

    def test_extended_handoff(self):
        report=read("sustained-audit")
        self.assertEqual(report["source"],digest(ROOT/"tools/rf_blend_pool_check.py"))
        self.assertEqual(report["solver"],digest(ROOT/"tools/rf_blend_pool.py"))
        self.assertEqual(report["roster"],digest(ROOT/"robofidelity/roster21.py"))
        self.assertNotEqual(report["resume"]["pid"],report["processes"][-1])
        self.assertEqual((report["updates"],report["identities"],report["decisions"]),(96,12,1572864))
        self.assertGreater(report["resets"],0)
        ref=read("sustained-ref")
        diff=[]
        for name in ("sustained-ref","sustained-flow","sustained-resume"):
            data=read(name)
            self.assertEqual(report["files"][name],digest(DATA/(name+".json")))
            pool=roster21.Pool(roster21.requests(data["first"],4,data["policy"]!="fifo"),policy=data["policy"])
            pool.restore(data["history"])
            self.assertTrue(pool.complete())
            self.assertEqual(len(data["history"]),12)
            for s,rows in data["records"].items():
                for u,(a,b) in enumerate(zip(ref["records"][s],rows,strict=True),1):
                    self.assertEqual(b["fields"]["optimizer_steps"],u*32)
                    self.assertEqual(b["fields"]["feedback_steps"],u*163840)
                    if a!=b:
                        diff.append((int(s),u,data["policy"]))
                        break
        self.assertEqual(sorted(diff),sorted((r["seed"],r["update"],r["policy"]) for r in report["differences"]))
        self.assertEqual(report["exact"],not diff)
        self.assertTrue(report["exact"])
        self.assertEqual(read("sustained-flow")["history"],read("sustained-resume")["history"])

    def test_early_counterexamples(self):
        for seed in orders.DEV[:4]:
            row=read("seed-"+str(seed))
            self.assertEqual(row["seed"],seed)
            self.assertEqual(len(row["receipts"]),20)
            self.assertEqual(set(row["arms"]),set(orders.arms(seed)))
            for k in orders.SINGLE:
                for i,example in enumerate(row["examples"]):
                    if row["assigned"][k]!=example["world"]:continue
                    expected=[[a[0]-b[0],a[1]-b[1]] for a,b in zip(row["arms"][k],row["arms"]["minus"],strict=True)]
                    self.assertEqual(expected,example["delta"])
                    break
                else:self.fail("missing selected world")
        d=read("seed-941005")["arms"]
        self.assertEqual([a[0]-b[0] for a,b in zip(d["best"],d["minus"])],[-15,-5,-3,6])

    def test_promotion(self):
        def pair():
            return dict(times={k:100 for k in plan.SCREEN},proofs={k:dict(exact=True) for k in plan.SCREEN if "_" in k},
                        veto=dict(accepted=1,changed=1))
        def repeat():
            return dict(times=dict(candidate=91,reference=100,repeat=101,high=104),shared=False,
                        proofs={k:dict(exact=True) for k in ("candidate","repeat")})
        for key in plan.CANDIDATES:
            a,b=pair(),pair()
            data=dict(outcomes=dict(stable32_random=dict(consistent=True)))
            a["times"][key]=90
            no=plan.choose([a,b],data)
            self.assertFalse(no["promotable"])
            self.assertIsNone(plan.decide(no,[repeat(),repeat()])["winner"])
            b["times"][key]=93
            pick=plan.choose([a,b],data)
            self.assertEqual(pick["candidate"],key)
            passed=plan.decide(pick,[repeat(),repeat()])
            self.assertEqual(passed["winner"],key)
            jobs=plan.expand(passed)
            self.assertEqual(len(jobs),26)
            self.assertEqual(jobs["q1-best"]["arm"],jobs["q1-twin"]["arm"])
            self.assertEqual(list(jobs),list(plan.expand(json.loads(json.dumps(passed,sort_keys=True)))))
            noisy=repeat()
            noisy["times"]["repeat"]=125
            self.assertIsNone(plan.decide(pick,[repeat(),noisy])["winner"])
            busy=repeat()
            busy["shared"]=True
            self.assertIsNone(plan.decide(pick,[repeat(),busy])["winner"])
            if key=="safe_wave":
                data["outcomes"]["stable32_random"]["consistent"]=False
                self.assertFalse(plan.choose([a,b],data)["promotable"])
            a["proofs"][key]["exact"]=False
            self.assertFalse(plan.choose([a,b],data)["promotable"])
