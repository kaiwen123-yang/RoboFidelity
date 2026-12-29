import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from tools import rf_turnalarm29 as h, rf_alarm29 as gpu
from robofidelity import alert29 as risk
try:
    import numpy as np
except ImportError:
    np=None


class Handoff(unittest.TestCase):
    def test_coverage(self):
        p=h.design()
        self.assertEqual(sum(v["kind"]=="branch" for v in p.values()),480)
        self.assertEqual(len(p),630)
        self.assertFalse(set(h.PANELS["learn"])&set(h.PANELS["trial"]))
        done=set()
        for k,j in p.items():
            self.assertTrue(j["cpu"] and set(j.get("needs",[])+j.get("after",[]))<=done)
            if j["kind"]=="state" and j["phase"]=="trial-warm":
                self.assertEqual(j["needs"],["fit-"+str(j["age"])])
            done.add(k)


@unittest.skipUnless(np is not None,"NumPy")
class Pairs(unittest.TestCase):
    def test_planning(self):
        pairs={}
        for s in h.study.HAND:
            for f,o in h.DRAWS:
                signals=np.zeros((16,1024,3))
                signals[:,:,0]=1
                signals[:,:,1]=s%3-1
                pairs[s,f,o]=dict(features=h.features(signals),results={
                    k:{"16":[20,1,0,0],"32":[20+(k=="slow")*3,1,0,0]} for k in h.TRAIN})
        m=json.loads(json.dumps(h.fit(pairs)))
        for (s,f,o),e in pairs.items():
            dec={k:h.decide(dict(phase="trial",arm=k,seed=s,future=f,age=384),e["features"],m)for k in h.TEST}
            self.assertEqual(dec["gain"]["action"],"slow")
            e["decisions"]=dec
            for k in h.TEST:
                e["results"][k]=e["results"][dec[k]["action"]]
        with patch.object(h.finger.review,"DRAWS",20):
            r=h.evaluate(pairs)
        self.assertEqual(r["results"]["gain"]["count"]["slow"],24)
        self.assertAlmostEqual(r["results"]["gain"]["success"]["estimate"],3*100/64)
        self.assertIsNone(r["events_by_draw"]["failure"]["auc"])
        z=np.zeros((1024,3))
        self.assertEqual(int((h.mask(z,"slow",11)[0]!=h.mask(z,"random",11)[0]).sum()),32)
        with self.assertRaises(ValueError):
            h.features(np.zeros((17,1024,3)))

    def test_pre_intervention_only(self):
        p=h.design()
        key="trial-hand-384-"+str(h.study.HAND[0])+"-0-0-slow"
        j=p[key]
        def run(root,folder,spec):
            for u in range(32):
                x=np.zeros((1024,3))
                seed=h.sim.stream(spec,"roster",u)
                v=h.finger.request(x,spec["arm"],seed)
                self.assertTrue(np.array_equal(v,h.mask(x,"random" if u<16 else "slow",seed)))
            return dict(eligible=True)
        fake=dict(train=list(h.study.HAND[1:]),test=[j["seed"]],priority=[.1,.8],
                  model=risk.fit([[0.]*10,[1.]*10],[[0.]*4,[1.]*4]))
        effect=dict(fake,model=risk.fit([[0.]*10,[1.]*10],[[0.,0.],[0.,0.]]))
        with patch.object(h,"models_for",return_value=dict(risk=[fake],slow=[effect],fast=[effect])),patch.object(h.finger,"branch",run):
            out=h.branch(None,None,j)
        self.assertEqual(out["decision"]["action"],"slow")

    def test_model_to_dispatch(self):
        ids=gpu.IDS
        stream={str(i):[{k:float(i%6) for k in risk.CHANNELS}for _ in range(512)]for i in ids}
        src={s:dict(strict=(s%6)*180,fall=s%10)for s in ids}
        def treated(root,base,u,x):
            labels={s:[.2,-.1] for s in ids}
            return risk.fit_block(ids,x,labels),dict(available=True,delta=labels,predicted=labels)
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            with patch.object(gpu,"telemetry",return_value={"history":stream}),patch.object(gpu,"receipt",return_value={}),patch.object(gpu.DEV.relay,"tracefile",return_value={}),patch.object(gpu,"rows",return_value=src),patch.object(gpu,"train_treatment",treated):
                self.assertTrue(gpu.fit(d,d,"control")["eligible"])
            out=gpu.read(d/"comparison.json")
            self.assertEqual(out["matched_choices"]["safe384"]["count"],24)
            self.assertEqual(out["matched_choices"]["against384"]["count"],0)
            model=gpu.read(d/"models.json")
            self.assertEqual(risk.rerun("triage29","gain448",ids[0],stream[str(ids[0])],model)[0][-1],(512,"keep"))
