import copy
import unittest

try:
    import numpy as np
except ImportError:
    np=None

from robofidelity import span02 as s
from tools import rf_span02 as study


class Schedule(unittest.TestCase):
    def test_scope(self):
        graph=study.design("fp")
        self.assertEqual(len(graph),268)
        self.assertEqual(graph["check"]["hold"][2],"fp")
        self.assertTrue(all(v["cpu"] for v in graph.values()))
        ready=set()
        for k,v in graph.items():
            self.assertTrue(set(v.get("after",[])+v.get("needs",[]))<=ready)
            ready.add(k)
            if v["kind"]=="span":
                self.assertEqual((v["steps"],v["robot"]),(512,"panda"))
                self.assertTrue(set(study.ALL).isdisjoint(study.METERS.values()))
                self.assertEqual(v["meter"] is not None,v["arm"] in s.PROBES)
        self.assertEqual(51*s.LENGTH+s.TAIL,512*32)


@unittest.skipIf(np is None,"array tests")
class Exposures(unittest.TestCase):
    def test_fixed_draw_and_continuous_exposure(self):
        masks={}
        for a in s.RANDOM:
            m,_=s.assignment(a,55,1,np.arange(16),np.zeros(4))
            masks[a]=m.repeat(8,axis=0)
            self.assertTrue((m.sum(0)==10).all() and (m.sum(1)==4).all())
        x=masks["eighty"]
        self.assertTrue(np.array_equal(masks["shift"],np.roll(x,-40,axis=0)))
        for i in range(4):
            self.assertTrue(np.array_equal(x[i*80],masks["eight"][8*i]))
            self.assertTrue(np.array_equal(x[i*80],masks["forty"][40*i]))
        self.assertEqual(int((x[1:]!=x[:-1]).sum()),24)
        self.assertEqual(int((masks["eight"][1:]!=masks["eight"][:-1]).sum()),312)

    def test_expected_relative_treatment(self):
        scores=np.array([1.,-3.,2.,2.])
        value=np.array([.5,.3,-.9,.6])
        for a in ("measure","progress","reverse","physical"):
            order,p=s.order(a,33,10,scores)
            self.assertAlmostEqual(sum(p),1.)
            self.assertGreaterEqual(min(p),.125)
            mean=sum(p[j]*s.innovation(dict(probability=p,order=[j,*[x for x in range(4) if x!=j]]),
                                        value[j],.27) for j in range(4))
            np.testing.assert_allclose(mean,value-value.mean(),atol=1e-13)
            if a=="progress":
                np.testing.assert_allclose(p,[.125,.125,.375,.375])
        self.assertTrue((s.order("physical",44,3,scores)[1]==.25).all())

    def test_audit_balances_every_world_and_rejects_future_changes(self):
        rng=np.random.default_rng(234)
        signals=rng.standard_normal((52,16))
        controls={}
        for arm in s.MODES:
            history=s.History(arm,9988)
            trials=[]
            for b,x in enumerate(signals):
                trials.append(history.begin(x))
                history.finish(float(rng.normal()) if b<51 and arm in s.PROBES else None)
            recorded=np.packbits(np.concatenate(trials).repeat(8,axis=0),axis=1,bitorder="little").tobytes()
            controls[arm]=recorded
            row=s.audit(arm,9988,history.decisions,recorded)
            self.assertEqual(row["fine_each"],4096)
            self.assertEqual(sum(row["first_group"]),51)
            broken=copy.deepcopy(history.decisions)
            broken[51]["prior"][0]+=1
            with self.assertRaises(ValueError):
                s.audit(arm,9988,broken,recorded)
            with self.assertRaises(ValueError):
                s.audit(arm,9988,history.decisions,recorded[2:])
        self.assertEqual(controls["quartile"],controls["measure"])
        self.assertNotEqual(controls["reverse"],controls["progress"])
