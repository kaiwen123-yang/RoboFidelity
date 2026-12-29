"""No future observation, no partner dependence, and no relabelling a failure as a speedup."""
import unittest
from tools import rf_alarm29 as run, rf_replay29 as repeat
from robofidelity import alert29 as a
try:
    import numpy as np
except ImportError:
    np=None


class Plans(unittest.TestCase):
    def test_plans(self):
        for name in a.SETS:
            plan=run.design(name,"b"*64)
            self.assertEqual(len(a.SETS[name]),sum(j["kind"]=="train" for j in plan.values()))
            self.assertEqual(plan["report"]["after"],list(plan)[:-1])
            for k in a.SETS[name]:
                self.assertEqual(plan[k]["updates"],512)
                self.assertIn("gate-"+k,plan[k]["needs"])
                self.assertEqual([plan[q]["step"] for q in plan[k+"-report"]["needs"][1:]],list(range(64,513,64)))
                self.assertEqual(len(plan[k]["seeds"]),24)
            self.check_plan(plan)
        self.check_plan(repeat.design())

    def check_plan(self,p):
        seen=set()
        for k,j in p.items():
            self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=seen)
            seen.add(k)

    def test_repeat(self):
        p=repeat.design()
        for k in repeat.ARMS:
            self.assertEqual(p[k]["updates"],512)
            self.assertEqual(len(p[k+"-report"]["needs"]),9)
            self.assertEqual(p["check-"+k]["needs"],[k+"-report"])
            self.assertIn("gate-"+k,p[k]["needs"])
            for field in ("bits","mode","seeds","path","layout"):
                self.assertEqual(p[k][field],repeat.first.design()[k][field])


@unittest.skipUnless(np is not None,"requires NumPy")
class Validation(unittest.TestCase):
    def setUp(self):
        self.ids=run.IDS
        self.rows=[{q:float((i+k)%13) for k,q in enumerate(a.CHANNELS)} for i in range(512)]
        self.x={s:[i*.03+j for j in range(16)] for i,s in enumerate(self.ids)}
        self.y={s:a.outcomes(.8,[.05*i,i/48]) for i,s in enumerate(self.ids)}
        self.seed=self.ids[2]
        self.models={str(u):dict(risk=a.train_models(self.ids,self.x,self.y),
                     effect=a.fit_block(self.ids,self.x,{s:[.1,-.01] for s in self.ids})) for u in a.CUTS}

    def test_signal_utility(self):
        c=a.scorecard([0,1,0,1],[.2,.8,.2,.8])
        self.assertEqual((c["auc"],c["fp"],c["tp"]),(1.,0,2))
        self.assertIsNone(a.scorecard([0,0],[.1,.2])["auc"])
        self.assertEqual(a.outcomes(.75,[.65,.1])[:2],[0.,1.])
        self.assertEqual(a.outcomes(.0,[.1,.0])[:2],[1.,0.])
        self.assertEqual(a.scorecard([1,0],[.5,.5])["auc"],.5)

    def test_no_own_outcome_and_no_future(self):
        alt=dict(self.y)
        alt[self.seed]=[10.,20.,30.,40.]
        learned=a.train_models(self.ids,self.x,alt)
        self.assertEqual(a.selected(learned,self.seed),
                         a.selected(self.models["384"]["risk"],self.seed))
        _,x=a.rerun("triage29","safe384",self.seed,self.rows,self.models)
        _,y=a.rerun("triage29","safe384",self.seed,self.rows[:384]+[{}]*128,self.models)
        self.assertEqual(x,y)
        with self.assertRaises(ValueError):
            a.input_vector(self.rows,384)
        with self.assertRaises(ValueError):
            a.fit_block(self.ids,self.x,{})

    def test_private_budgets(self):
        for name,arms in a.SETS.items():
            for arm in arms:
                z,e=a.rerun(name,arm,self.seed,self.rows,self.models)
                self.assertLessEqual(sum(o["active"] for o in e),1)
                if name=="pulse29":
                    self.assertEqual(z.count((256,"keep")),64)
                    self.assertEqual(z.count((128,"keep")),448)
                if name=="triage29":
                    k=int(arm[-3:])
                    self.assertEqual(z[:k],[(0,"keep")]*k)
                    if arm.startswith(("gain","safe")):
                        self.assertEqual(z[-1][0],256 if k==384 else 512)
                    if arm.startswith("against"):
                        self.assertEqual(z[-1][0],0)
                if name=="protect29":
                    self.assertIn(sum(x!=(0,"keep") for x in z),(0,64))

    def test_malformed_metric_or_decision_fails(self):
        ids=self.ids
        history={s:self.rows[:2] for s in ids}
        events={s:[] for s in ids}
        trace=dict(trajectory={str(s):[dict(metrics=run.hash_log(m)) for m in history[s]] for s in ids},
            costs=[dict(high=128*32*24,quota=[128]*24,proposed=[128]*24) for _ in range(2)])
        self.assertEqual(run.validate_trace("watch29","control",trace,history,events,{},2),{128:48})
        trace["costs"][0]["quota"][0]=256
        with self.assertRaises(ValueError):
            run.validate_trace("watch29","control",trace,history,events,{},2)
        trace["costs"][0]["quota"][0]=128
        trace["trajectory"][str(ids[0])][0]["metrics"]="corrupted"
        with self.assertRaises(ValueError):
            run.validate_trace("watch29","control",trace,history,events,{},2)

    def test_private_tensor_dispatch(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("PyTorch exercised on D54")
        t.set_num_threads(1)
        cases=[(0,"keep"),(0,"reserve"),(0,"swap16"),(256,"swap16"),(128,"keep"),(512,"keep")]
        scores=t.randn((6,512),generator=t.Generator().manual_seed(612))
        ids=[(i,384)for i in range(6)]
        q=t.tensor([64,128,256,128,256,128])
        mask=t.arange(512)[None,:]<q[:,None]
        signal=-scores
        x,y=a.dispatch(t,ids,scores,mask,q,cases,signal)
        self.assertEqual(y.tolist(),[64,128,256,256,128,512])
        self.assertTrue(t.equal(y,x.sum(1)))
        self.assertEqual(int((mask[2]!=x[2]).sum()),32)
        for i,item in enumerate(cases):
            sl=slice(i,i+1)
            b,c=a.dispatch(t,ids[sl],scores[sl],mask[sl],q[sl],[item],signal[sl])
            self.assertTrue(t.equal(b[0],x[i]))
            self.assertEqual(c[0],y[i])
