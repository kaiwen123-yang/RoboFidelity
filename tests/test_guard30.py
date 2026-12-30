"""Protocol tests for the D54 recovery extension. No accelerator required."""
import json
from itertools import product
import unittest
from unittest.mock import patch
from pathlib import Path

from robofidelity import guard30 as p
from tools import rf_guard30 as g,rf_hand30 as hand,rf_scan30 as scan

try:
    import numpy as np
except ImportError:
    np=None


class Schedule(unittest.TestCase):
    def test_full_jobs(self):
        plans={k:g.design(k,{g.PREV[k]:k.rjust(64,"0")}) for k in p.ARMS}
        self.assertEqual(sum(map(len,p.ARMS.values())),40)
        self.assertEqual(list(g.PREV.values()),["protect29",*list(p.ARMS)[:-1]])
        for k,d in plans.items():
            seen=set()
            for key,j in d.items():
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                seen.add(key)
            self.assertIn(g.PREV[k],d["compile"]["hold"][0])
            for arm in p.ARMS[k]:
                j=d[arm]
                self.assertEqual(j["updates"],512)
                self.assertEqual(len(j["seeds"]),24)
                self.assertIn("gate-"+arm,j["needs"])
                self.assertEqual(d["gate-"+arm]["needs"],["p1-"+arm,"p2-"+arm])
                self.assertEqual(j["python"],"py40" if k=="bridge30" else "py42")
                self.assertEqual([d[z]["step"] for z in d[arm+"-report"]["needs"][1:]],list(g.DEV.POINTS))
        self.assertEqual(plans["anchor30"]["fit"]["needs"],["signal-report","full64-report"])
        self.assertTrue(all(j["cpu"] for j in scan.design().values()))

    def test_last_64_and_boundary(self):
        def replay(arm):
            return p.replay("anchor30",arm,1,[{}]*512,{})[0]
        self.assertEqual(replay("signal"),[128]*512)
        for arm in ("full64","random64"):
            self.assertEqual(replay(arm),[128]*448+[512]*64)
        self.assertEqual(sum(replay("front64")),sum(replay("full64")))
        self.assertEqual(replay("half64"),[128]*448+[256]*64)
        self.assertEqual(replay("full128"),[128]*384+[512]*128)
        with self.assertRaises(ValueError):
            p.choices("anchor30","signal",1,512,(),{},[])

    def test_grid_is_complete(self):
        arms=["full64"]+[a for a in p.CELL if not a.startswith("price")]
        self.assertEqual({p.numeric(k) for k in arms},{(30,a,b,-1.) for a,b in product(p.GRID.values(),repeat=2)})
        self.assertEqual(p.numeric("h8l7"),(30,1e-8,1e-7,-1.))
        self.assertEqual(p.numeric("price78"),(30,1e-7,1e-8,-1.))
        for k in ("tier30","grade30"):
            for a in p.ARMS[k]:
                q=p.replay(k,a,1,[{}]*512,{})[0]
                self.assertEqual(q,[0]*512 if a.startswith("price") else [128]*448+[512]*64)

    def test_optimistic_bound(self):
        a={1:[7,2],2:[5,1],3:[6,2]}
        b={1:[9,3],2:[6,4],3:[5,1]}
        for n in range(10):
            choices=[sum(v[0] for v in r) for r in product(*[(a[s],b[s]) for s in a]) if sum(v[1] for v in r)<=n]
            self.assertEqual(p.envelope(a,b,n)["best"],max(choices,default=None))
        with self.assertRaises(ValueError):
            p.envelope(a,{1:b[1]},4)

    def test_no_v3_from_pilot(self):
        states={"check-"+k:"blocked" for k in g.replay.ARMS}
        states["p1-legacy"]="done"
        with patch.object(g,"read",return_value=dict(states=states)):
            self.assertFalse(g.bridge(Path("."))["eligible"])
            states["check-restored"]="done"
            match=dict(trace=dict(eligible=True),same_verdict=True,different=0,panels=576)
            with patch.object(g,"receipt",return_value=match),patch.object(g,"sha",return_value="id"):
                self.assertEqual(g.bridge(Path("."))["reference"],"restored")
                match["different"]=1
                with self.assertRaises(ValueError):
                    g.bridge(Path("."))

    def test_hand_protocol(self):
        plans=hand.design()
        self.assertEqual(plans["source"]["hold"][2],hand.PRIOR)
        self.assertTrue(set(hand.PANELS).isdisjoint(sum(hand.h.PANELS.values(),())))
        self.assertTrue(all(j["cpu"] for j in plans.values()))
        self.assertEqual(sum(j["kind"]=="branch" for j in plans.values()),384)
        prior=hand.h.design()
        for a in hand.h.AGES:
            for s in hand.study.HAND:
                for f,o in hand.h.DRAWS:
                    k=f"pair-learn-hand-{a}-{s}-{f}-{o}"
                    self.assertIn(k,prior)
                    spec=prior[k]
                    self.assertNotEqual(hand.h.sim.stream(spec,"roster",0),
                                        hand.h.sim.stream(dict(spec,phase=hand.PHASE),"roster",0))

    def test_events_disjoint(self):
        self.assertEqual(p.targets((.45,.1),(.3,.05))[:2],[1.,0.])
        self.assertEqual(p.targets((.6,.1),(.5,.2))[:2],[0.,1.])
        self.assertEqual(p.targets((.48,.1),(.6,.2))[:2],[0.,0.])
        with self.assertRaises(ValueError):
            p.targets((1.01,0.),(.3,.1))


@unittest.skipIf(np is None,"numpy")
class Warning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log=[{k:(u%17)+i/10 for i,k in enumerate(p.FIELDS)} for u in range(512)]
        ids=cls.ids=list(g.IDS)
        rows=cls.rows=[dict(seed=s,u=u,x=p.history(cls.log[:u]),y=p.targets((.3,.1),(.2,.2)))
                       for s in ids for u in p.CUTS]
        cls.models=dict(warning=p.train(rows,ids),gain=p.learn.fit_block(ids,
                     {s:p.history(cls.log[:448]) for s in ids},{s:[.02,-.01] for s in ids}))

    def test_oof_and_future_exclusion(self):
        s=self.ids[0]
        sel=p.learn.selected(self.models["warning"],s)
        self.assertNotIn(s,sel["train"])
        changed=[dict(q,y=[1.]*6) if q["seed"]==s else q for q in self.rows]
        self.assertEqual(sel,p.learn.selected(p.train(changed,self.ids),s))
        self.assertFalse(p.warn(self.models["warning"],s,448,p.history(self.log[:448]))["fade"])
        with self.assertRaises(ValueError):
            p.choices("guard30","gain64",s,448,self.log,self.models,[])
        with self.assertRaises(ValueError):
            p.history(self.log[:255]+[{k:float("nan") for k in p.FIELDS}])

    def test_window_and_selection(self):
        for k in g.WARN:
            for a in p.ARMS[k]:
                q,r=p.replay(k,a,self.ids[0],self.log,self.models)
                self.assertEqual(r[-1]["u"],448)
                self.assertEqual(q[-64:],[512 if r[-1]["take"] else 128]*64)
                if k=="window30":
                    self.assertEqual((q.count(128),q.count(256),q.count(512)),(384,64,64))
                if k=="guard30":
                    self.assertEqual(q[:448],[128]*448)
                    if a in ("safe64","gain64","reverse64"):
                        self.assertEqual(r[-1]["take"],a!="reverse64")
                json.dumps(r,allow_nan=False)

    def test_native_hand_model(self):
        rng=np.random.default_rng(1)
        pairs={(s,f,o):dict(features=rng.standard_normal(10).tolist(),
                results={k:{"16":[15,8,0,0],"32":[20,7,0,0]}for k in hand.BASE})
               for s in hand.study.HAND for f,o in hand.h.DRAWS}
        models=hand.h.fit(pairs)
        models["warning"]=p.train(hand.examples(pairs),hand.study.HAND)
        s=hand.study.HAND[0]
        for a in hand.ARMS:
            j=dict(phase=hand.PHASE,age=384,arm=a,seed=s,future=0)
            d=hand.decide(j,pairs[s,0,0]["features"],models)
            self.assertIn(d["action"],hand.BASE)
            if a=="safe":
                self.assertEqual(d["action"],"random")
            json.dumps(d,allow_nan=False)


if __name__=="__main__":
    unittest.main()
