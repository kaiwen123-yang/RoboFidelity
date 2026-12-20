"""CPU checks for CUDA receipts, identifiability, escalation and actual E12 clocks."""
from pathlib import Path
from statistics import median
import hashlib
import json
import unittest
from robofidelity import fuse_plan as p, fuse_line
from tools import rf_fuse_receipt as frozen

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/fuse20"


def read(key):
    return json.loads((DATA/(key+".json")).read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


class Fuse(unittest.TestCase):
    def test_frozen_control(self):
        result=read("frozen-e12")
        self.assertEqual(result["solver"],sha(ROOT/"robofidelity/fuse_line.py"))
        self.assertEqual(result["runner"],sha(ROOT/"tools/rf_fuse_control.py"))
        self.assertEqual(result["hash_matches"],168)
        self.assertEqual(len(result["rows"]),24)
        live=json.loads((ROOT/"data/joint20/dec20-prefix320.json").read_bytes())["completed"]["f1-fine"]
        for r in result["rows"]:
            self.assertEqual(r["strict"],live["final"][str(r["seed"])][r["panel"]])
        for key,field in (("strict","passed"),("fall","fall"),("limit","joint_limit"),
                          ("nonfinite","nonfinite"),("warnings","warnings")):
            self.assertEqual(sum(x[key] for x in result["rows"]),live["by_point"]["512"][field])
        path=ROOT/"local/fuse20"
        if (path/"control.json").exists() and (path/"f1-fine-512.json").exists():
            self.assertEqual(frozen.extract(path/"f1-fine-512.json",path/"control.json"),result)

    def test_binding(self):
        d=read("plan")
        for name,expected in d["pins"].items():
            self.assertEqual(sha(ROOT/name),expected,name)
        for k,v in d["evidence"].items():
            self.assertEqual(sha(DATA/(k+".json")),v,k)
        old=read("initial-registration")
        self.assertEqual([k for k in d if d[k]!=old[k]],["pins"])
        self.assertEqual([k for k in d["pins"] if d["pins"][k]!=old["pins"][k]],["tools/rf_fuse_queue.py"])
        self.assertEqual(read("dry")["source"],sha(ROOT/"tools/rf_fuse_dry.py"))
        self.assertEqual(read("dry")["queue"],d["pins"]["tools/rf_fuse_queue.py"])
        self.assertIsNone(d["deadline"])
        pilot,screen=p.cases()
        self.assertEqual((pilot,screen),(d["pilot"],d["screen"]))
        self.assertEqual(list(screen),d["sequence"])
        self.assertEqual(len(screen),38)
        self.assertEqual(list(screen)[18].split("-")[-1],list(screen)[19].split("-")[-1])
        self.assertEqual(p.expand(dict(winner="dual",fast_fixed=[])),d["conditional_example"])
        self.assertEqual(len(d["conditional_example"]),16)
        all_seeds=set()
        for branch in (pilot,screen,d["conditional_example"]):
            seeds={s for v in branch.values() for s in v["seeds"]}
            self.assertFalse(seeds&all_seeds)
            all_seeds.update(seeds)
        self.assertEqual(len(all_seeds),40)

    def test_eligibility(self):
        clocks={b:{k:100. for k in p.SCREEN} for b in (1,2)}
        status={b:{k:True for k in p.SCREEN} for b in (1,2)}
        self.assertEqual(p.expand(p.select(clocks,status)),{})
        for b in (1,2):
            clocks[b]["dual"]=91.
            clocks[b]["fastperiod"]=98.
        sel=p.select(clocks,status)
        self.assertEqual(sel["winner"],"dual")
        jobs=p.expand(sel)
        self.assertEqual(jobs["q1-event"]["layout"],"dual")
        self.assertEqual(jobs["q1-fine"]["kernel"],"fixed")
        self.assertEqual(jobs["q1-period"]["kernel"],"mvjt")
        status[2]["dual"]=False
        self.assertIsNone(p.select(clocks,status)["winner"])
        status[2]["dual"]=True
        clocks[2]["dual"]=100.01
        self.assertIsNone(p.select(clocks,status)["winner"])
        clocks[2]["dual"]=90.
        status[2]["rotate"]=False
        self.assertIsNone(p.select(clocks,status)["winner"])
        del clocks[1]["low"]
        with self.assertRaises(ValueError):
            p.select(clocks,status)

    def test_qualification(self):
        def sample(u,winner):
            ok=winner and u>=320
            return dict(passed=900 if ok else 0,straight=300 if ok else 0,now=300 if ok else 0,
                        lag30=300 if ok else 0,attained=ok,fall=0,nonfinite=0,joint_limit=0)
        def trial(count,unit):
            return p.quality({u:{s:sample(u,s<count) for s in range(8)} for u in p.POINTS},
                             {u:unit*u for u in p.POINTS})
        for m,n in ((0,0),(2,3),(4,0)):
            d=p.compare_quality(trial(m,1),trial(n,2))
            self.assertFalse(d["quality_guard"])
            self.assertIsNone(d["matched_saving_pct"])
        a=trial(4,1)
        self.assertEqual(a["events"]["0"]["first"],320)
        self.assertEqual(a["events"]["0"]["ready_s"],384)
        self.assertIsNone(a["events"]["7"]["ready_s"])
        d=p.compare_quality(a,trial(4,2))
        self.assertEqual(d["matched_saving_pct"],50.)
        self.assertEqual(d["horizon_s"],512)
        self.assertEqual(d["alternative"]["restricted_s"],448)
        self.assertFalse(p.compare_quality(dict(a,violations=1),trial(4,2))["quality_guard"])
        self.assertEqual(read("dry")["historical"]["confirmed"],4)

    def test_line_and_state(self):
        for n,b in [(1024,6),(3072,6),(4096,12)]:
            x=read("mass-"+str(n))
            self.assertEqual(x["requested"],list(fuse_line.MODES))
            self.assertEqual(x["variants"],sha(ROOT/"robofidelity/fuse_line.py"))
            for k,v in x["summary"].items():
                self.assertTrue(v["admissible"] and v["event_match"])
                self.assertEqual(v["exact_decisions"],9)
                self.assertEqual(v["timed_hash_matches"],b)
                for row in x["rates"]:
                    self.assertEqual(row[k]["final"],row["fixed"]["final"])
                if k.startswith("mv"):
                    self.assertGreater(x["hooks"][k]["variant"]["fused_dispatches"],0)
        with self.assertRaises(ValueError):
            fuse_line.specialize("unknown","unknown",False)

    def test_stream_and_permutation(self):
        for name in ("route-check","route-4096","route-mvjt"):
            r=read(name)
            self.assertEqual(r["exec"],sha(ROOT/"tools/rf_fuse_exec.py"))
            self.assertEqual(r["binary"],read("plan")["binary"])
            self.assertTrue(all(r["valid"].values()))
            self.assertEqual(len(r["identity"]),6)
            for row in r["rows"]+r["identity"]:
                self.assertTrue(all(not v for v in row["delta"].values()))
            for k,comp in r["timing"].items():
                for base,d in comp.items():
                    ratios=[v["ms"][k]/v["ms"][base] for v in r["rows"]]
                    self.assertAlmostEqual(100*(1-median(ratios)),d["median_pct"])
                    self.assertEqual(sum(x<1 for x in ratios),d["wins"])
        for pair in read("intervals")["rows"]:
            a=pair["dual"]
            self.assertEqual(pair["two"]["overlap_ms"],0)
            self.assertAlmostEqual(a["overlap_ms"],max(0,min(a["high"][1],a["low"][1])-
                                                        max(a["high"][0],a["low"][0])))
        slots=read("slots-dual")
        self.assertEqual(slots["reference"],json.loads((ROOT/"data/accel20/slots-1.json").read_bytes())["reference"])
        self.assertTrue(slots["exact"] and read("slots-audit")["exact"])
        self.assertEqual(sum(slots["ticks"].values()),25)

    def test_phases(self):
        for data in read("phases")["cases"].values():
            self.assertEqual(len(data["steps"]),300)
            for n in (1024,4096):
                steps=[r for r in data["steps"] if r["width"]==n]
                self.assertEqual(len(steps),150)
                for step in steps:
                    live=[r for r,_,_ in step["iterations"]]
                    self.assertEqual(live[0],n)
                    self.assertEqual(live,sorted(live,reverse=True))
                line=sum(x+y for r in steps for _,x,y in r["iterations"])
                self.assertAlmostEqual(line/sum(r["ns"] for r in steps),data["summary"][str(n)]["pooled_line_share"])

    def test_pilots(self):
        refs=read("pilot-ref")
        for key,result in read("pilot-audit").items():
            r=read(key)
            self.assertTrue(result["exact"])
            self.assertEqual(len(result["states"]),9)
            self.assertEqual(len(result["logs"]["log_fields"]),17)
            self.assertEqual(r["steps_all"],16384000)
            self.assertEqual(r["masks"],refs["masks"])
            self.assertEqual(r["source"],sha(ROOT/"tools/rf_fuse_train.py"))
            for seed,data in r["learners"].items():
                self.assertEqual(data["init"],refs["learners"][seed]["init"])
                for u,v in data["checkpoints"].items():
                    self.assertEqual(v["actor"],refs["learners"][seed]["checkpoints"][u]["actor"])
