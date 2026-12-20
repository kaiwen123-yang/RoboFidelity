"""CPU-only integrity and arithmetic checks on the Go2 D54 speed study."""
from pathlib import Path
import json
import hashlib
import statistics as ss
import unittest

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/speed20/gpu"


def read(k):
    return json.loads((DATA/(k+".json")).read_bytes())


def sha(p):
    return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()


class Speed(unittest.TestCase):
    def test_stages(self):
        for n in (512,2048,4096):
            v=read(f"stages-{n}")
            self.assertEqual(v["source"],sha("tools/rf_speed_trace.py"))
            self.assertEqual(v["cuda"],sha("robofidelity/speed_stamp.cu"))
            self.assertEqual(len(v["records"]),20)
            steps=[s for r in v["records"] for s in r["steps"]]
            self.assertEqual(len(steps),200)
            for row in steps:
                a=row["active"]
                self.assertEqual(a[0],n)
                self.assertEqual(sorted(a,reverse=True),a)
                self.assertGreater(min(a),0)
                self.assertEqual(sum(v["tags"][k]=="iteration" for k,_ in row["intervals"]),len(a))
                self.assertEqual(sum(v["tags"][k]=="cholesky" for k,_ in row["intervals"]),len(a)+1)
                self.assertTrue(all(t>=0 for _,t in row["intervals"]))
            self.assertAlmostEqual(sum(sum(s["active"]) for s in steps)/(200*n),v["summary"]["mean_iterations"])
            self.assertEqual(sum(r["warnings"] for r in v["records"]),0)
            self.assertTrue(0<v["summary"]["solve_mean_share"]<1)

    def test_variants(self):
        for n in (512,2048,4096):
            a=read(f"kernel-{n}")
            self.assertEqual(a["variants"],sha("robofidelity/speed_solver.py"))
            self.assertEqual(a["tool"],sha("tools/rf_speed_solver.py"))
            self.assertEqual(a["errors"],{})
            self.assertEqual((len(a["summary"]),len(a["rates"])),(9,18))
            for k,row in a["summary"].items():
                self.assertTrue(all(t[k]["final"]==t["fixed"]["final"] for t in a["rates"]))
                self.assertTrue(all(not any(d["differences"]) for d in a["checks"][k]))
                gain=[100*(1-t[k]["ms"]/t["fixed"]["ms"]) for t in a["rates"]]
                self.assertAlmostEqual(ss.median(gain),row["median_saving_pct"])
                self.assertEqual(sum(g>0 for g in gain),row["wins"])

    def test_updates(self):
        for m,graphs in [("N_q50",320),("L_q50",640)]:
            a=read("update-"+m)
            self.assertEqual(a["source"],sha("tools/rf_speed_update.py"))
            self.assertTrue(all(a["match"].values()))
            for u in a["updates"]:
                self.assertEqual(u["counts"]["graph"],graphs)
                self.assertEqual(u["counts"]["minibatch"],256)
            self.assertAlmostEqual(sum(a["fraction"].values()),1.)

    def test_pool(self):
        for u in (128,384):
            a=read(f"pool-c02-high-{u}-1")
            self.assertEqual(a["source"],sha("tools/rf_speed_pool.py"))
            self.assertEqual(a["quotas"],sha("data/speed20/budget/schedule.json"))
            self.assertEqual(a["indices"],list(range(20)))
            for rec in a["records"]:
                for k in ("shared","permuted","padded"):
                    p=rec["data"][k]
                    self.assertEqual(p["fields"],rec["data"]["separate"]["fields"])
                    self.assertEqual(p["nominal"],5*(4096+sum(rec["counts"])))
                    self.assertEqual(len(p["fields"]),11)
                    self.assertGreaterEqual(p["executed"],p["nominal"])
                    self.assertEqual(p["warnings"],0)
            for k,v in a["ms"].items():self.assertAlmostEqual(v,sum(ss.median(r["data"][k]["ms"]) for r in a["records"]))

    def test_temporal(self):
        plan=read("confirmation")
        self.assertEqual(plan["code"],sha("tools/rf_speed_follow.py"))
        self.assertEqual(plan["trainer"],sha("tools/rf_speed_train.py"))
        self.assertEqual(plan["budget"],sha("data/speed20/budget/heads.json"))
        self.assertEqual(len(plan["matrix"]),23)
        base=read("pulse-batch")
        solo=read("pulse-solo")
        self.assertEqual(solo["actors"]["965001"],base["actors"]["965001"])
        self.assertEqual(solo["choices"],[[[[vote[0]],[choice[0]]] for vote,choice in update]for update in base["choices"]])
        for name in ("pulse-batch","pulse-coarse","pulse-fine","pulse-offset","pulse-period","pulse-raw",
                     "kernel-h64","kernel-combo","kernel-cone3"):
            d=read(name)
            self.assertEqual(d["source"],plan["trainer"])
            self.assertEqual(d["pretrained"],plan["budget"])
            if name.startswith("kernel"):
                self.assertEqual(d["actors"],base["actors"])
                self.assertEqual(d["choices"],base["choices"])
            decisions=d["updates"]*32*d["width"]
            selected=sum(sum(choice) for update in d["choices"] for _,choice in update)
            self.assertEqual(d["substeps"],512*50*(decisions+selected))
            self.assertAlmostEqual(d["fine_pct"],100*selected/decisions)
            self.assertEqual(d["split_calls"],sum(len(set(choice))>1 for update in d["choices"] for _,choice in update))
            self.assertTrue(all(pair[1]<.00006 for pair in d["clocks"]))

    def test_delivered_work(self):
        d=read("account")
        self.assertEqual(d["source"],sha("tools/rf_speed_account.py"))
        self.assertEqual(sum(v["confirmed"] for v in d["screen"].values()),42)
        for v in d["interference"].values():
            self.assertAlmostEqual(v["combined_actions_s"],sum(131072/q["mean_s"] for q in v["queues"].values()))

    def test_gate_bound(self):
        c=read("coupling")
        self.assertEqual(c["code"],sha("tools/rf_speed_coupling.py"))
        self.assertEqual(c["phase"],sha("data/speed20/gpu/phase.json"))
        self.assertEqual(read("phase")["code"],sha("tools/rf_speed_phase.py"))
        for g in c["results"]:
            i=0
            for wave in g["counts"]:
                for values in zip(*wave):
                    self.assertEqual(g["pmin"][i],(max(values)-min(values))/16)
                    self.assertEqual(g["observed"][i],32*g["pmin"][i])
                    self.assertGreaterEqual(g["p_independent"][i],g["pmin"][i])
                    i+=1
            self.assertEqual(i,260)
            self.assertEqual(g["private_mismatch"],0)

    def test_same_work(self):
        paired=read("r1-paired")
        self.assertEqual(paired["registration"],sha("data/speed20/gpu/confirmation.json"))
        self.assertEqual(paired["source"],sha("tools/rf_speed_follow.py"))
        self.assertEqual(read("r1-protected")["high"],read("r1-matched")["high"])
        for key,v in paired["paired"][0].items():
            r=read("r1-"+key)
            self.assertEqual(r["seeds"],list(range(966001,966009)))
            self.assertEqual(r["updates"],8)
            self.assertEqual(r["substeps"],v["substeps"])
            self.assertEqual(r["split_calls"],v["split"])
            self.assertAlmostEqual(sum(r["clock_s"]),v["elapsed_s"])
            for step,counts in zip(r["choices"],r["high"]):
                self.assertEqual(list(map(sum,zip(*[v[1] for v in step]))),counts)

    def test_quality(self):
        d=read("quality")
        self.assertEqual(d["plan"]["source"],sha("tools/rf_speed_quality.py"))
        self.assertEqual((d["complete"],d["failed"],d["replayed"]),(120,[],2))
        allrows={(r["arm"],r["seed"],r["mode"]):r for r in d["matched"]}
        self.assertEqual(len(allrows),120)
        for (arm,seed,mode),r in allrows.items():
            base=allrows[arm,seed,"fine"]
            self.assertEqual(r["success"]-base["success"],r["gain"]-r["loss"])
            self.assertLessEqual(r["success"],30)
            self.assertLessEqual(r["fall"],36)
            self.assertEqual(r["limits"],0)
            self.assertLessEqual(50*r["actions"],r["work"])
            self.assertGreaterEqual(100*r["actions"],r["work"])
            if mode=="fine":self.assertEqual(r["work"],100*r["actions"])
        for mode,expected in zip(d["plan"]["modes"],[526,525,525,526,523]):
            self.assertEqual(sum(r["success"] for r in d["matched"] if r["mode"]==mode),expected)
