"""Check receipts, numerical rejection policy and both directions of conditional admission."""
from pathlib import Path
from statistics import median
import hashlib
import json
import unittest

from robofidelity import impact_plan as plan,impact21 as study

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/impact21"


def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(k):return json.loads((DATA/(k+".json")).read_bytes())


class Impact(unittest.TestCase):
    def test_bindings(self):
        gpu,cpu=read("plan"),read("cpu-plan")
        self.assertEqual(gpu["cpu"],sha(DATA/"cpu-plan.json"))
        for d in (cpu,gpu):
            for k,h in d["pins"].items():self.assertEqual(sha(ROOT/k),h,k)
            self.assertIsNone(d["deadline"])
        self.assertEqual(study.cases(),cpu["tasks"])
        self.assertEqual((len(cpu["tasks"]),len(cpu["groups"])),(192,24))
        for k,h in gpu["evidence"].items():self.assertEqual(sha(DATA/(k+".json")),h,k)
        self.assertEqual(plan.pilot(),gpu["pilot"])
        self.assertEqual(plan.screen(),gpu["screen"])
        self.assertEqual(list(plan.screen()),gpu["order"])
        self.assertEqual(len(gpu["order"]),80)
        self.assertEqual([k[3:] for k in gpu["order"][:40]],[k[3:] for k in gpu["order"][40:][::-1]])
        d=read("dry")
        self.assertEqual(d["source"],sha(ROOT/"tools/rf_impact_dry.py"))
        self.assertEqual(d["registration"],sha(DATA/"plan.json"))
        self.assertEqual(set(d["rows"]),set(gpu["screen"]))
        for k,r in d["rows"].items():
            if "_" in k:
                self.assertEqual(r["masks"],d["rows"][k.split("_")[0]]["masks"])
        self.assertEqual((d["null_events"],d["swap"],d["hold"]),(0,512,512))
        self.assertTrue(all(min(x["swaps"].values())>0 and x["matched_updates"]==1 for x in d["pulses"].values()))

    def test_kernel(self):
        for n in range(512,4097,512):
            a=read(f"core-{n}")
            self.assertFalse(a["errors"])
            self.assertEqual(a["variants"],sha(ROOT/"robofidelity/deep21.py"))
            for k in ("deep","relay"):
                h=a["hooks"][k]["variant"]
                self.assertGreater(h["lines"],0)
                self.assertEqual(h["elided"],h["lines"])
                self.assertTrue(a["summary"][k]["admissible"])
                self.assertEqual(a["summary"][k]["exact_decisions"],9)
                for r in a["rates"]:
                    self.assertEqual(r[k]["final"],r["fixed"]["final"])
                    self.assertEqual(r[k]["warning"],r["fixed"]["warning"])
                for x,y in zip(a["checks"][k],a["checks"]["fixed"],strict=True):
                    self.assertEqual(x["controls"],y["controls"])
        self.assertEqual(read("resources")["source"],sha(ROOT/"tools/rf_impact_resources.py"))

    def test_trace(self):
        a=read("trace")
        self.assertEqual(a["binary"],read("plan")["binary"])
        self.assertEqual(len(a["rows"]),40)
        rows=[r for r in a["rows"] if r["k"] not in (0,4096)]
        self.assertEqual(len(rows),24)
        for k in a["methods"]:
            values=[r["ms"][k]/r["ms"]["olddual"] for r in rows]
            self.assertAlmostEqual(100*(1-median(values)),a["stats"]["mixed"][k]["median_pct"])
            saving=100*(1-sum(r["ms"][k] for r in rows)/sum(r["ms"]["olddual"] for r in rows))
            self.assertAlmostEqual(saving,a["stats"]["mixed"][k]["pooled_pct"])
        self.assertTrue(all(set(r["order"])==set(a["methods"]) for r in a["rows"]))

    def test_cpu(self):
        first=read("b8445-320-704211")
        self.assertEqual(read("branches-01")["results"],study.effect([first]))
        for k,r in first["arms"].items():
            self.assertEqual(r["steps"],1024000-(50 if k=="minus" else 0))
            self.assertEqual(len(r["passed"]),2)

    def test_admission(self):
        def block():
            return dict(times={k:100. for k in plan.SCREEN},
                        proofs={k:dict(exact=True) for k in plan.SCREEN if "_" in k})
        def clean():
            return dict(times=dict(candidate=91.,reference=100.,repeat=101.,high=110.),
                        proofs={k:dict(exact=True) for k in ("candidate","repeat")},shared=False)
        for key in plan.CANDIDATES:
            x,y=block(),block()
            x["times"][key]=85
            rejected=plan.choose([x,y])
            self.assertFalse(rejected["promotable"])
            self.assertFalse(plan.decide(rejected,[clean(),clean()])["winner"])
            y["times"][key]=92
            pick=plan.choose([x,y])
            self.assertEqual(pick["candidate"],key)
            winner=plan.decide(pick,[clean(),clean()])
            self.assertEqual(winner["winner"],key)
            jobs=plan.expand(winner)
            fixed=plan.base(key) in plan.FIXED
            self.assertEqual((len(plan.recheck(pick)),len(plan.long_runs(winner))),(6,8) if fixed else (8,24))
            self.assertEqual(jobs["q1-best"]["arm"],jobs["q1-twin"]["arm"])
            self.assertEqual(list(jobs),list(plan.expand(json.loads(json.dumps(winner,sort_keys=True)))))
            for a in ("noise","busy","drift"):
                adverse=clean()
                if a=="noise":adverse["times"]["repeat"]=130.
                if a=="busy":adverse["shared"]=True
                if a=="drift":adverse["proofs"]["candidate"]["exact"]=False
                self.assertFalse(plan.decide(pick,[clean(),adverse])["winner"])
            y["proofs"][key]["exact"]=False
            self.assertFalse(plan.choose([x,y])["promotable"])

    def test_controls_and_pilots(self):
        evidence=read("verification")
        self.assertEqual(evidence["plan"],sha(DATA/"plan.json"))
        self.assertEqual(evidence["source"],sha(ROOT/"tools/rf_impact_snapshot.py"))
        baseline=json.loads((ROOT/"data/fuse20/frozen-e12.json").read_bytes())
        for method in ("deep","relay"):
            row=evidence["controls"][method]
            self.assertEqual(row["sha"],evidence["gates"]["evidence"]["control-"+method])
            self.assertEqual(row["rows"],[t["row_sha256"] for t in baseline["rows"]])
            self.assertEqual((row["signals"],row["worlds"],row["passed"],row["falls"]),(168,9216,6203,433))
        self.assertEqual(set(evidence["proofs"]),set(plan.pilot())-{"pilot-serial"})
        self.assertTrue(all(v["exact"] for v in evidence["proofs"].values()))
        self.assertEqual(len(evidence["proofs"]["pilot-peers"]["shared"]),4)
        reference=evidence["pilots"]["pilot-serial"]["masks"]
        for k,r in evidence["pilots"].items():
            self.assertEqual(r["reads"],48 if plan.pilot()[k]["reuse"] else 64)
            self.assertEqual(r["steps"],16384000)
            if k!="pilot-peers":self.assertEqual(r["masks"],reference)

    def test_first_age(self):
        d=read("parent320")
        self.assertEqual(d["plan"],sha(DATA/"cpu-plan.json"))
        self.assertEqual(d["source"],sha(ROOT/"tools/rf_impact_snapshot.py"))
        self.assertEqual([r["key"] for r in d["groups"]],[study.key(*g) for g in study.groups()[:8]])
        self.assertEqual(d["groups"][0]["sha"],sha(DATA/"b8445-320-704211.json"))
        results=d["summary"]["results"]
        for label,record in results.items():
            target,ref=label.split("_")
            diff=lambda g,i:g["arms"][target][i]-g["arms"][ref][i]
            for k,i in (("passed_mean",0),("fall_mean",1)):
                self.assertEqual(sum(diff(g,i) for g in d["groups"])/8,record[k][-1])
            self.assertEqual(sorted({diff(g,3) for g in d["groups"]}),record["cost_difference"])
        for p in range(4):
            a,b=d["groups"][p],d["groups"][p+4]
            self.assertEqual(a["choices"],b["choices"])
            for k in ("best","last","event","random"):
                self.assertEqual(d["pairs"][p][k],[[g["arms"][k][j]-g["arms"]["minus"][j]
                                                  for j in (0,1)] for g in (a,b)])

    def test_corrected_limit_panel(self):
        from tools.rf_impact_effects_v2 import response
        case=read("b8445-320-704211")
        self.assertEqual(response(case,"best"),(0,34,0))
        case["arms"]["minus"]["limits"]=[3,1]
        case["arms"]["best"]["limits"]=[0,5]
        self.assertEqual(response(case,"best"),(0,34,4))
        case["arms"]["best"]["steps"]-=1
        with self.assertRaises(ValueError):response(case,"best")
