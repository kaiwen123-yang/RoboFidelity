"""Check split independence, paired decision contracts, fixed 128 and failure accounting."""
import tempfile
import unittest
from pathlib import Path
from collections import Counter
from unittest.mock import patch

from tools import rf_seat28 as study
from robofidelity import seat28 as s
try:
    import numpy as np
except ImportError:
    np=None


class Schedule(unittest.TestCase):
    def test_isolated_dependencies(self):
        for name,expected in ((study.PILOT,10),("seatgo28",1248),("seathand28",624)):
            jobs=study.design(name,"a"*64)
            seen=set()
            for key,j in jobs.items():
                self.assertTrue(j["cpu"])
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                self.assertEqual(j["python"],study.PY[j["robot"]])
                seen.add(key)
            self.assertEqual(Counter(q["kind"] for q in jobs.values())["branch"],expected)
            self.assertEqual(jobs["report"]["after"],list(jobs)[:-1])
            if name==study.PILOT:
                continue
            platform=study.MAINS[name]
            self.assertEqual(jobs["release"]["hold"],["../cause28/lanes-complete.json#plan","==",study.CAUSE])
            self.assertEqual(jobs["build-"+study.PY[platform]]["needs"],["release"])
            splits=[q for q in jobs.values() if q["kind"]=="fit"]
            cross=Counter(i for v in splits for i in v["test"])
            self.assertEqual(cross,dict.fromkeys(study.SEEDS[platform],1))
            for fit in splits:
                self.assertFalse(set(fit["train"])&set(fit["test"]))
                self.assertEqual(set(fit["train"]),{jobs[k]["seed"] for k in fit["needs"]})
            for q in jobs.values():
                if q["kind"]!="branch":
                    continue
                if q["phase"]=="test":
                    self.assertIn(q["seed"],jobs[q["needs"][1]]["test"])
                    self.assertEqual(jobs[q["state"]]["phase"],"warm-test")
                else:
                    self.assertEqual(q["phase"],"label")
                    self.assertEqual(q["points"],[1,8,32])
                    self.assertEqual(jobs[q["state"]]["phase"],"warm")

    def test_hand_recovery_preserves_all_main_branches(self):
        pilot=study.design(study.HAND_CHECK)
        self.assertEqual(len(pilot),9)
        self.assertTrue(all(j["robot"]=="hand" for j in pilot.values()))
        old=study.design("seathand28",study.ORIGINAL)
        new=study.design(study.HAND_RETRY,"c"*64)
        self.assertEqual(new["build-py42"]["hold"],["../seatcheck28/lanes-complete.json#plan","==","c"*64])
        old["build-py42"]["hold"]=new["build-py42"]["hold"]
        self.assertEqual(old,new)

    def test_hand_judge_error_boundaries(self):
        import math
        x=dict(support_yaw=[math.pi-.001]+[math.pi]*31,hold=[9]+[10]*31,
               drop=[False]*32,limited=[False]*32,tip_changes=[2,1]+[2]*30,
               qualified=[False,False]+[True]*30)
        panels=[dict(scenario=k,per_case=x,success=30,drop=0,limit=0) for k in (3,4)]
        r=study.sim.hand_detail([3,4],panels)
        self.assertEqual((r["below_angle"],r["short_hold"],r["few_changes"]),(2,2,2))
        with self.assertRaisesRegex(ValueError,"scene identity"):
            study.sim.hand_detail([4,3],panels)
        x["qualified"][0]=True
        with self.assertRaisesRegex(ValueError,"verdict"):
            study.sim.hand_detail([3,4],panels)

    def test_recount_depends_on_unchanged_branches(self):
        audit=study.design(study.RECOUNT)
        self.assertEqual(len(audit),3)
        for key,j in list(audit.items())[:-1]:
            self.assertEqual(j["kind"],"recount")
            batch,h=study.REPLAY[j["robot"]]
            self.assertEqual(j["hold"],[f"../{batch}/lanes-complete.json#plan","==",h])
            self.assertEqual(key,j["key"])
            self.assertEqual(study.design(batch)[key]["kind"],"pair")
        for name,robot in study.ACTIVE.items():
            orig="seatgo28" if robot=="go" else "seathand28"
            old=study.design(orig,"f"*64)
            new=study.design(name,"e"*64)
            k="build-"+study.PY[robot]
            self.assertEqual(new[k]["hold"],["../seatpair28/lanes-complete.json#plan","==","e"*64])
            old[k]["hold"]=new[k]["hold"]
            self.assertEqual(old,new)

    def test_streams(self):
        stream=study.sim.stream
        q=dict(seed=3,age=448,robot="go",phase="label",order=0,future=0)
        for key in ("first","roster","noise","order"):
            self.assertEqual(stream(q,key,0),stream(dict(q,arm="sixteen"),key,0))
            self.assertNotEqual(stream(q,key,0),stream(dict(q,phase="test"),key,0))
        for key in ("first","roster"):
            self.assertEqual(stream(q,key,0),stream(dict(q,future=1),key,0))
        self.assertNotEqual(stream(q,"noise",0),stream(dict(q,future=1),"noise",0))
        self.assertNotEqual(stream(q,"order",1),stream(dict(q,order=1),"order",1))
        self.assertEqual(stream(q,"noise",3),stream(dict(q,order=1),"noise",3))

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as f:
            root=Path(f)
            study.write(root/"state/a.json",dict(state="blocked"))
            report=study.summary(root,dict(after=["a"]))
            self.assertFalse(report["eligible"])
            self.assertIsNone(report["formal_speedup"])
            self.assertNotIn("contrasts",report)


@unittest.skipUnless(np is not None,"NumPy")
class Decisions(unittest.TestCase):
    def signals(self,n):
        z=np.random.default_rng(308)
        return dict(x=z.normal(size=(n,6)),prior=z.normal(size=n),event=z.normal(size=n))

    def test_exact_allowance(self):
        for task,n in s.WIDTH.items():
            signals=self.signals(n)
            models={a:np.ones((6,3)) for a in s.SIZES}
            self.assertEqual(s.steps(task),655360 if task=="go" else 389120)
            for u in (0,1,6,31):
                for k in s.RULES+s.LABELS+("copy",):
                    m=s.decision(k,1048+u,u,signals,models)
                    blob=s.validate(m,n)
                    self.assertEqual(len(blob),32*n//8)
                    self.assertEqual(int(m.sum()),4096)
                    if k=="rotate":
                        self.assertTrue((m.sum(0)==4096//n).all())
                    if u and k in s.LABELS:
                        np.testing.assert_array_equal(m,s.decision("base",1048+u,u,signals))
                    m[3,np.flatnonzero(~m[3])[0]]=True
                    with self.assertRaises(ValueError):
                        s.validate(m,n)

    def test_signed(self):
        for n in (512,1024):
            for key in range(8):
                choices,_=s.proposal(n,key)
                x=self.signals(n)["x"]
                for arm,count in s.SIZES.items():
                    a,b=choices["base"],choices[arm]
                    self.assertEqual(len(set(a)&set(b)),128-count)
                    np.testing.assert_array_equal(s.difference(x,a,b),-s.difference(x,b,a))
            sets,_=s.proposal(n,21)
            sig=self.signals(n)
            diff=s.difference(x,sets["base"],sets["sixteen"])
            model={"sixteen":np.column_stack([diff,diff,-diff])}
            base=s.decision("base",21,0,sig)
            np.testing.assert_array_equal(base,s.decision("safe16",21,0,sig,model))
            np.testing.assert_array_equal(base,s.decision("reverse16",21,0,sig,model))
            self.assertEqual(int((base!=s.decision("gain16",21,0,sig,model)).sum()),32*32)

    def test_predictor_rejects_leaks(self):
        z=[dict(seed=i,age=256,size=a,x=[.1]*6,delta=[1.,2.,3.]) for i in range(4) for a in s.SIZES]
        train=list(range(4))
        self.assertEqual(set(s.fit(z,train,[4])),set(s.SIZES))
        for bad in (z+[z[0]],z[:-1]):
            with self.assertRaises(ValueError):
                s.fit(bad,train,[4])
        with self.assertRaises(ValueError):
            s.fit(z,train,[2])

    def test_complete_pairs_count_swaps_across_worlds_at_each_action(self):
        for robot,n in s.WIDTH.items():
            for phase in ("pilot","label","test"):
                x=self.signals(n)
                models={a:np.ones((6,3)) for a in s.SIZES}
                arms={"pilot":study.ROLES,"label":s.LABELS,"test":s.RULES}[phase]
                j=dict(seed=309,age=448,robot=robot,future=1,order=0,phase=phase)
                draw=study.sim.stream(j,"roster",0)
                rows={}
                masks={}
                for arm in arms:
                    masks[arm]=np.stack([s.decision(arm,study.sim.stream(j,"roster",u),u,x,models) for u in range(2)])
                    rows[arm]=dict(job=dict(j,arm=arm),parent=1,learner=2,first=dict(input=3,noise=4,seed=draw),
                                   points={"2":dict(score=dict(values=[19,1,0]))},final=9,requests=1)
                def audit(root,k,r):
                    return x,masks[k],[dict(noise=u,order=u,actor=0) for u in range(2)]
                def invoke():
                    return study.pair(None,dict(j,needs=list(arms)))
                with patch.object(study,"receipt",lambda root,k:rows[k]),patch.object(study,"audit_one",audit):
                    result=invoke()
                    self.assertTrue(result["eligible"])
                    if phase=="test":
                        self.assertEqual(set(result["results"]),set(s.RULES))
                        continue
                    self.assertEqual(set(result["contrasts"]),set(s.SIZES))
                    if phase=="pilot":
                        rows["copy"]["final"]=10
                        self.assertFalse(invoke()["eligible"])
                        rows["copy"]["final"]=9
                    # One corrupt action among 32 with the correct total seat count.
                    masks["sixteen"][0,17]=masks["one"][0,17]
                    with self.assertRaisesRegex(ValueError,"exchange count"):
                        invoke()

    def test_persistent_second_intervention(self):
        rows={}
        j=dict(seed=13,order=1,age=448,robot="go",future=1,phase="label")
        x=self.signals(512)
        draw=study.sim.stream(j,"roster",0)
        for arm in s.LABELS:
            rows[arm]=dict(job=dict(j,arm=arm),parent=1,learner=2,first=dict(input=3,noise=4,seed=draw),
                           points={"32":dict(score=dict(values=[30,1,0]))},final=9,requests=1)
        def audit(root,k,r):
            a=s.decision(k,draw,0,x)
            late=s.decision(k if k=="one" else "base",draw+5,0,x)
            return x,np.stack([a,late]),[dict(noise=0,order=0,actor=0)]
        with patch.object(study,"receipt",lambda root,k:rows[k]),patch.object(study,"audit_one",audit):
            with self.assertRaisesRegex(ValueError,"only the first"):
                study.pair(None,dict(j,needs=list(rows)))

    def test_model_to_summary_with_known_effect(self):
        for name,robot in study.MAINS.items():
            ids=study.SEEDS[robot]
            p=study.design(name,"c"*64)
            rows={}
            def get(_,k):
                return rows[k]
            with patch.object(study,"receipt",get),patch.object(study,"read",return_value={"state":"done"}):
                for k,j in p.items():
                    kind=j["kind"]
                    if kind=="pair" and j["phase"]=="label":
                        d=dict(x=[1.,0,0,0,0,0],ranks=dict(prior=1,event=-1),
                               delta={t:[1.,-1.,0.] for t in ("1","8","32")})
                        rows[k]=dict(job=j,parent=1,learner=2,observation=3,first_noise=4,seed_draw=5,
                                     contrasts=dict(one=d,sixteen=d))
                    elif kind=="label":
                        rows[k]=dict(job=j,**study.label(None,j))
                    elif kind=="fit":
                        rows[k]=dict(job=j,**study.fit(None,j))
                    elif kind=="pair":
                        scores={a:{"32":[1 if a=="gain16" else 0,0,0]} for a in s.RULES}
                        rows[k]=dict(job=j,results=scores,parent=1,change_world_actions={"gain16":[512,0]})
                    elif kind=="control":
                        rows[k]=dict(job=j,**study.control(None,j))
                # Exercise the real resampling code on each platform, with a small synthetic draw count.
                with patch.object(study.review,"DRAWS",30):
                    result=study.summary(Path("."),p["report"])
                    self.assertEqual(result["identities"],list(ids))
                    self.assertEqual(result["changed"]["gain16"]["changed"],len(ids)*2)
                    self.assertAlmostEqual(result["held_exchange_vs_coin"]["448"]["one"]["success_pp"]["estimate"],.5)
                    point=study.summary(Path("."),p["effect-448"])
                    self.assertGreater(point["exchange"]["one"]["versus_coin"]["prior"]["local_slope"]["success_pp"]["estimate"],0)


class Registration(unittest.TestCase):
    def test_remote_plans(self):
        root=Path(__file__).resolve().parents[1]
        def reg(name):
            return study.read(root/f"data/review28/{name}.json")
        cfg=study.read(root/"config/acceleration.json")["current"]
        group=cfg["fixed_128_20261228"]
        self.assertEqual(sum(group["cpu_after_release"].values()),reg("cause28")["cpu_capacity"])
        self.assertEqual(group["high_per_action"],s.K)
        self.assertEqual(group["swap_sizes"],list(s.SIZES.values()))
        self.assertEqual(reg("cause28")["plan"],study.CAUSE)
        self.assertEqual(study.ORIGINAL,reg(study.PILOT)["plan"])
        self.assertEqual(group["pilots"],dict.fromkeys(study.ACTIVE,study.RECOUNT))
        self.assertEqual(set(group["pilots"]),set(group["cpu_after_release"]))
        self.assertEqual(set(group["superseded"]),{*study.MAINS,study.HAND_RETRY})
        replaced={k:v["superseded_by"] for k,v in cfg["registered"].items() if "superseded_by" in v}
        self.assertEqual(set(group["superseded"]),set(replaced))
        self.assertEqual(set(replaced.values()),set(study.ACTIVE))
        for old,new in replaced.items():
            self.assertEqual(reg(old)["jobs"]["release"],reg(new)["jobs"]["release"])
        self.assertEqual(group["raw_pilots"],{k:v[0] for k,v in study.REPLAY.items()})
        for key,v in study.REPLAY.values():
            self.assertEqual(reg(key)["plan"],v)
        for name,robot in study.ACTIVE.items():
            self.assertEqual(reg(name)["source"],reg(study.RECOUNT)["source"])
            self.assertEqual(reg(name)["cpu_capacity"],group["cpu_after_release"][name])
            orig="seatgo28" if robot=="go" else "seathand28"
            a,b=reg(name)["jobs"],reg(orig)["jobs"]
            k="build-"+study.PY[robot]
            self.assertEqual(a[k]["hold"][2],reg(study.RECOUNT)["plan"])
            b[k]["hold"]=a[k]["hold"]
            self.assertEqual(a,b)
        self.assertEqual(reg(study.HAND_CHECK)["source"],reg(study.HAND_RETRY)["source"])
        self.assertEqual(reg("seatgo28")["source"],reg(study.PILOT)["source"])
        for name in [study.PILOT,*study.MAINS,study.HAND_CHECK,study.HAND_RETRY,study.RECOUNT,*study.ACTIVE]:
            actual=reg(name)
            expected=study.design(name,reg(study.pilot_for(name))["plan"])
            self.assertEqual(list(expected),actual["order"])
            self.assertIsNone(actual["deadline"])
            self.assertEqual(actual["cpu_capacity"],cfg["registered"][name]["max_workers"])
            for k,j in expected.items():
                q=dict(actual["jobs"][k])
                if j["kind"]=="state":
                    self.assertEqual(len(q.pop("parent")),64)
                    self.assertEqual(len(q.pop("prior")),64)
                    if j["robot"]=="hand":
                        self.assertIn(j["seed"],study.sim.grip.BLOCKS[q.pop("group")])
                        self.assertEqual(len(q.pop("actor")),64)
                self.assertEqual(j,q)
