"""No GPU or SSH. Exercise the executed schedule, frozen gates and paired inputs."""
import copy
from pathlib import Path
import unittest
from unittest.mock import patch

from robofidelity import stages as s
from robofidelity.six import digest
from tools import rf_stage_eval, rf_stage_finish, rf_stage_train, rf_stage_report as report
from tools import rf_stage_publish as publish
from tools.rf_six_campaign import load
from tools.rf_stage_audit import check_blocks

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"data/stages"


class Stages(unittest.TestCase):
    def test_frozen(self):
        plan=load(BASE/"design.json")
        self.assertEqual(plan["main"],list(s.MAIN))
        self.assertEqual(plan["order"],list(s.ORDER))
        self.assertEqual(plan["initial"],digest(ROOT/"data/six/preflight.json"))
        self.assertEqual(digest(BASE/"design.json"),load(BASE/"checks/reuse.json")["matrix"])
        for rel,h in plan["programs"].items():
            self.assertEqual(h,digest(ROOT/rel))
        for arm,entry in plan["reuse"].items():
            self.assertEqual(entry["record"],digest(ROOT/f"data/six/training/{arm}-512.json"))
            for u,h in entry["evals"].items():
                self.assertEqual(h,digest(ROOT/f"data/six/evaluation/{arm}-{u}.json"))
        self.assertTrue(callable(rf_stage_eval.loader()))
        self.assertTrue(callable(rf_stage_train.build()))

    def test_equal_cost(self):
        self.assertEqual(s.periodic(8),list(range(0,32,4)))
        for n in range(33):
            self.assertEqual(len(s.periodic(n)),n)
        for arms,cost in [(("late128","early128"),524288000),
                          (("late256","early256"),629145600),
                          (("adaptive","ramp","uniform20","reverse"),681574400)]:
            self.assertEqual({s.expected_steps(a) for a in arms},{cost})
        for a,b in [("late128","early128"),("late256","early256"),("ramp","reverse")]:
            self.assertEqual(s.PROFILE[a],s.PROFILE[b][::-1])

    def test_every_update(self):
        for arm in s.ORDER:
            sch=s.Scheduler(arm)
            rows=[]
            for u in range(512):
                for j in range(32):
                    val=(1000 if u%5==2 else 1)+(j%7)*.001
                    sch.take(val if arm=="adaptive" and u<384 else None)
                b=sch.blocks[-1]
                target=s.PROFILE[arm][u//128]
                self.assertEqual(len(b["fine"]),b["quota"])
                if arm=="adaptive" and u<384:
                    self.assertLessEqual(abs(target-b["quota"]),4)
                    for i in range(4):
                        self.assertEqual(sum(j//8==i for j in b["fine"]),
                            (i+1)*b["quota"]//4-i*b["quota"]//4)
                else:
                    self.assertEqual(b["fine"],s.periodic(target))
                if u%8==7:
                    self.assertEqual(b["unspent"],0)
                    self.assertEqual(sch.world_steps*512,s.expected_steps(arm,u+1))
                rows.append(dict(update=u+1,block=b,physics_per_lane=sch.world_steps*512))
            self.assertEqual(check_blocks(arm,rows).fine,s.scheduled(arm))
            if arm=="adaptive":
                self.assertGreater(len({b["quota"] for b in sch.blocks[:128]}),1)
                self.assertTrue(all(b["quota"]==32 and not b["risk"] for b in sch.blocks[384:]))
                rows[0]["block"]["fine"].clear()
                with self.assertRaises(ValueError):
                    check_blocks(arm,rows)

    def test_adaptive_rejects_invalid(self):
        for value in [None,float("nan"),float("inf"),-1.]:
            with self.assertRaises(ValueError):
                s.Scheduler("adaptive").take(value)
        with self.assertRaises(ValueError):
            s.expected_steps("adaptive",7)

    def test_prefix_and_job_accounting(self):
        jobs=list(rf_stage_finish.jobs())
        self.assertEqual([u for arm,u in jobs[:8]],[512]*8)
        self.assertEqual(len(jobs),64)
        self.assertEqual(len(set(jobs)),64)
        self.assertEqual(sum(u<=s.PARENTS.get(arm,("",0))[1] for arm,u in jobs),20)
        x=load(BASE/"checks/late128-128.json")
        y=load(ROOT/"data/six/training/low-512.json")
        self.assertTrue(rf_stage_eval.reusable("late128",128,x,y))
        self.assertFalse(rf_stage_eval.reusable("late128",448,x,y))
        bad=copy.deepcopy(x)
        bad["learners"]["8442"]["checkpoints"]["128"]["actor"]="different"
        self.assertFalse(rf_stage_eval.reusable("late128",128,bad,y))
        bad=copy.deepcopy(x)
        bad["learners"]["8444"]["prefix"]["first_mismatch"]=100
        self.assertFalse(rf_stage_eval.reusable("late128",128,bad,y))
        self.assertTrue(rf_stage_eval.reusable("late128",64,bad,y))

    def test_score_equivalence(self):
        rec=report.historical("learning")
        data=load(report.old.BASE/"evaluation/learning-512.json")
        timer=load(report.old.BASE/"evaluation/learning-512.time")
        clock=dict(timer,source=digest(ROOT/"tools/rf_stage_eval.py"))
        self.assertEqual(report.fresh(data,clock,rec,512),report.old.evaluate(report.old.BASE,rec,512))
        data["rows"][0]["checkpoint"]="changed"
        with self.assertRaises(ValueError):
            report.fresh(data,clock,rec,512)

    def test_observed_switch(self):
        v=load(BASE/"checks/switch-late128.json")
        self.assertEqual(v["receipt"],digest(BASE/"checks/late128-384.json"))
        self.assertEqual(v["audit"],digest(ROOT/"tools/rf_stage_switch.py"))
        self.assertEqual(v["same_prefix_pairs"],3072)
        self.assertEqual(set(map(int,v["learners"])),set(s.SEEDS))
        self.assertEqual([x["update"] for x in v["window"]],list(range(384,393)))
        self.assertEqual([x["fine"] for x in v["window"]],[0]+[32]*8)
        self.assertTrue(all(z["first_change"]==385 for z in v["learners"].values()))
        for x in v["window"]:
            self.assertEqual(x["physics"],s.expected_steps("late128",x["update"]))
        replay=load(BASE/"checks/replay.json")
        self.assertEqual(replay["origin"],report.historical("learning")["verified"]["schedule_hash"])
        self.assertEqual(replay["scheduler"],digest(ROOT/"robofidelity/stages.py"))
        self.assertEqual([z["schedule"]["fine"] for z in replay["phases"]],[1024,2048,3072,4096])

    def test_historical_cost_and_confirmation(self):
        rec=report.historical("learning")
        obs,clocks={},{}
        for u in report.STEPS:
            obs[u],clocks[u]=report.old.evaluate(report.old.BASE,rec,u)
        g=report.group(rec,obs,clocks,0.)
        self.assertEqual(g["new_eval_s"],0)
        self.assertEqual(g["confirmed"],1)
        self.assertEqual(g["hits"][8444],[448,512])
        self.assertEqual(g["first_and_confirmation_s"][8444][-1],g["train_and_eval_s"])
        self.assertEqual(g["train_and_eval_s"],load(report.old.BASE/"summary.json")
                         ["groups"]["learning"]["train_and_eval_s"])

    def test_completed_wave(self):
        r=report.training(BASE/"records/late128-512.json","late128")
        ref=report.historical("low")
        self.assertEqual(r["by_phase"],[0,0,0,4096])
        self.assertEqual(r["physics_per_lane"],report.historical("periodic")["physics_per_lane"])
        self.assertTrue(all(report.reusable("late128",u,r,ref) for u in report.STEPS[:6]))
        self.assertFalse(any(report.reusable("late128",u,r,ref) for u in report.STEPS[6:]))
        for seed,d in r["learners"].items():
            for u in ("448","512"):
                self.assertNotEqual(d["checkpoints"][u]["actor"],ref["learners"][seed]["checkpoints"][u]["actor"])
        next_wave=load(BASE/"checks/early128-8.json")
        self.assertEqual(next_wave["fine"],256)
        self.assertEqual(next_wave["physics_per_lane"],s.expected_steps("early128",8))
        for v in next_wave["learners"].values():
            self.assertEqual(v["prefix"],dict(parent="high",end=8,first_mismatch=None,
                                             unequal_records=0,different_actors=[]))

    def test_transfer_waits_for_client_and_keeps_binary(self):
        payload=b"\x00\x04\r\n\x80\xff"
        def client(cmd,*,stdin,stdout,timeout,check):
            self.assertEqual(stdin,publish.subprocess.DEVNULL)
            self.assertEqual(timeout,10)
            self.assertTrue(check)
            stdout.write(payload)
        with patch.object(publish.subprocess,"run",side_effect=client):
            self.assertEqual(publish.remote("fixture","/fixture/stages18","cat sample",10),payload)
        with patch.object(publish.subprocess,"run",side_effect=publish.subprocess.TimeoutExpired("ssh",10)):
            with self.assertRaises(publish.subprocess.TimeoutExpired):
                publish.remote("fixture","/fixture/stages18","cat sample",10)

    def test_release_never_replaces(self):
        path=BASE/"design.json"
        match=(path.stat().st_size,"sha256:"+digest(path))
        with patch.object(publish,"asset_state",return_value={path.name:match}), \
             patch.object(publish.subprocess,"run") as cmd, patch.object(publish,"say"):
            publish.upload(path)
            cmd.assert_not_called()
        with patch.object(publish,"asset_state",return_value={path.name:(1,"wrong")}), \
             patch.object(publish.subprocess,"run") as cmd, self.assertRaises(ValueError):
            publish.upload(path)
            cmd.assert_not_called()


if __name__=="__main__":
    unittest.main()
