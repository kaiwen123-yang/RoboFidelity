"""Checks for the immutable interim snapshot; no SSH, GPU or local archives needed."""
import json
import hashlib
from pathlib import Path
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/audit20"


def read(name):
    return json.loads((DATA/name).read_bytes())


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class CheckDecember(unittest.TestCase):
    def test_input_binding(self):
        for data,program,key in [
            ("go2","snapshot","source"),("persistence","persistence","source"),
            ("residual","residual","source"),("alert","alert","source"),
            ("validation-plan","fresh","code"),("validation-plan","persistence","model")]:
            prefix="rf_behavior_" if data=="go2" else "rf_go2_"
            self.assertEqual(read(data+".json")[key],digest(ROOT/"tools"/(prefix+program+".py")))
        for v in read("support.json")["results"]:
            self.assertEqual(v["source"],digest(ROOT/"tools/rf_go2_support.py"))
            self.assertEqual(v["evaluation"],digest(ROOT/"tools/rf_quality_behavior.py"))

    def test_paired_scores(self):
        x=read("go2.json")
        self.assertEqual((x["summary"]["waves"],len(x["rows"])),(25,200))
        d={(v["arm"],v["seed"]):v for v in x["rows"]}
        self.assertEqual(len(d),200)
        self.assertEqual(len(x["summary"]["common"]),12)
        for arm,stats in x["summary"]["table"].items():
            rows=[r for (k,s),r in d.items() if k==arm]
            self.assertEqual(len(rows),8 if arm=="high" else 16)
            for r in rows:
                v=r["final"]
                self.assertEqual(sum(v[k] for k in ("passed","before","settle","restart","exchange","unfinished")),960)
                self.assertEqual(v["straight"]+v["now"]+v["lag30"],v["passed"])
                self.assertEqual(v["attained"],v["passed"]>=816 and min(v[k] for k in
                     ("straight","now","lag30"))>=256 and v["fall"]<=11 and not(v["nonfinite"] or v["joint_limit"]))
            for k,den in (("passed",960),("fall",1152)):
                self.assertAlmostEqual(stats["rates"][k],100*sum(r["final"][k] for r in rows)/(len(rows)*den))
            self.assertEqual(stats["confirmed"],sum(r["confirmed"] is not None for r in rows))
        for name,paired in x["summary"]["paired"].items():
            a,b=name.split("-")
            seeds={s for k,s in d if k==a}&{s for k,s in d if k==b}
            self.assertEqual(len(seeds),paired["passed"]["n"])
            self.assertAlmostEqual(sum(d[a,s]["final"]["passed"]-d[b,s]["final"]["passed"] for s in seeds)
                                   /len(seeds)/9.6,paired["passed"]["mean"])
        self.assertEqual(d["N_guard",941001]["final"]["exchange"],939)

    def test_warning_and_contacts(self):
        a=read("alert.json")
        official={(r["arm"],r["seed"]):r["final"] for r in read("go2.json")["rows"]}
        matrix=[0]*4
        for r in a["rows"]:
            k=r["wave"][4:],r["seed"]
            self.assertEqual(official[k]["exchange"],r["exchange"])
            z=r["training_counts"]
            self.assertEqual(r["alarm"],2*(z[-1]+1)<z[2]+1)
            matrix[2*int(not r["alarm"])+int(r["exchange"]<480)]+=1
        self.assertEqual(matrix,[2,1,2,195])
        cases=read("support.json")["results"]
        self.assertEqual(len(cases),12)
        for r in cases:
            self.assertEqual(r["scores"]["denominator"],30)
            for k,n in r["summary"].items():
                self.assertEqual(n,sum(z[k]>0 for z in r["visits"]))

    def test_frozen_split(self):
        candidates=read("validation-plan.json")
        future=sum(candidates["confirmation"],[])
        self.assertEqual(len(set(future)),32)
        for row in read("persistence.json")["results"]:
            train=set(row["development_seeds"])
            test=set(row["held_out_seeds"])
            self.assertFalse(train&test or (train|test)&set(future))
            self.assertEqual((len(train),len(test),len(row["rows"])),(8,8,96))
            self.assertEqual(row["partner_change_private"],0)
            self.assertEqual([sum(r["events"][i] for r in row["rows"]) for i in range(4)],row["events"])
        for r in read("residual.json")["results"]:
            self.assertEqual(r["totals"]["total_seats"],4*len(r["rows"])*20)
            for entry in r["rows"]:
                cost=entry["cost"]
                self.assertAlmostEqual(cost["guard"]+cost["event"],cost["guard_fill"]+cost["guard_tie"])

    def test_release_and_retirement(self):
        cat=read("inventory.json")
        assets=cat["assets"]
        self.assertEqual(len(assets),284)
        old=read("retired.json")
        seen=set(map(str,cat["local_verified"]+old["verified_live"]))|set(old["matches"])
        self.assertEqual(set(assets)-seen,{"900488934"})
        self.assertEqual(digest(ROOT/"docs/quality-explorer.html"),assets["900488934"]["sha256"])
        self.assertEqual(old["removed_bytes"],sum(v["bytes"] for v in old["packages"].values()))
        for p,v in old["packages"].items():
            self.assertEqual(v["sha256"],assets[str(v["id"])]["sha256"])
            self.assertTrue(v["unlinked"])
        members=read("legacy-members.json")
        removed=read("removed-members.json")
        self.assertEqual(digest(DATA/"legacy-members.json"),removed["manifest_sha256"])
        self.assertEqual((len(members),sum(v[2] for v in members.values())),(removed["absent"],removed["bytes"]))
        for key in ("legacy","screen"):
            r=read(key+".json")
            self.assertEqual(r["source"],digest(ROOT/"tools/rf_visual_diagnosis.py"))
            self.assertEqual((r["frames"],r["fps"]),(600,50))
            self.assertEqual(read("delivery.json")[key+".mp4"]["sha256"],r["video"])
