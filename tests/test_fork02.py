import itertools
from pathlib import Path
import unittest

try:
    import numpy as np
except ImportError:
    np=None

from robofidelity import fork02 as f
from tools import rf_fork02 as study
from tools.rf_pool import read


class Design(unittest.TestCase):
    def test_calendar_free_disjoint_blocks(self):
        identities=[]
        for name,(b,prev) in study.BLOCKS.items():
            original=read(Path("data/review02")/(prev+".json"))
            plan=study.design(b,prev,original["plan"])
            self.assertEqual(len(plan),81)
            seen=set()
            ids=set()
            for k,j in plan.items():
                self.assertTrue(j["cpu"])
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=seen)
                if j["kind"]=="effect":
                    self.assertEqual(j["parent"],study.PARENT)
                    self.assertTrue(set(j["panels"]).isdisjoint(study.original.SCENES))
                    self.assertEqual(j["needs"],["verify-"+j["robot"]])
                    ids.add(j["seed"])
                if j["kind"]=="verify":
                    self.assertEqual(j["hold"][2],original["plan"])
                seen.add(k)
            self.assertEqual(len(ids),12)
            identities.append(ids)
        self.assertFalse(identities[0]&identities[1])
        self.assertEqual(identities[0]|identities[1],set(study.original.SEEDS))


@unittest.skipIf(np is None,"NumPy required for numeric tests")
class ForkEvidence(unittest.TestCase):
    def test_exact_substep_and_current_information(self):
        for robot in study.original.ROBOTS:
            signal=np.linspace(-1.,1.,16)
            m=f.quota_masks(signal,robot,45,256)
            self.assertTrue(np.array_equal(m,f.quota_masks(signal,robot,45,256)))
            self.assertTrue((m[:4,0].sum(0)==1).all())
            self.assertTrue((m[:,1:]==m[0,1:]).all())
            self.assertEqual(np.flatnonzero(m[0,0]).tolist(),[12,13,14,15])
            self.assertEqual((8*(10*64+10*m.sum((1,2)))).tolist(),[6400]*5+[7360,6080])
            self.assertEqual(len({study.seed(dict(robot=robot,seed=45,age=256),name,k)
                                   for name in ("noise","order") for k in range(2)}),4)

    def test_factorial_moments_even_with_common_shifts(self):
        # Enumerate independent binary futures and orders and their interaction.
        x=np.array([-1.,-1.,1.,1.])
        rows=[]
        for a,b,c,d in itertools.product((-1.,1.),repeat=4):
            noise=np.array([a,b])[:,None,None]
            order=np.array([c,d])[None,:,None]
            actual=x*(2+3*noise+5*order+7*noise*order)+19*noise-2*order+100
            z=f.decompose(actual)
            self.assertAlmostEqual(z["total"],sum(z[k] for k in ("repeatable","action_noise","shuffle","interaction")))
            rows.append(z)
        for field,v in (("repeatable",4.),("action_noise",9.),("shuffle",25.),("interaction",49.)):
            self.assertAlmostEqual(np.mean([q[field] for q in rows]),v)

    def test_sign_reversal_and_tie_handling(self):
        d=np.array([1.,1.,-1.,-1.])
        x=np.array([[d,d],[-d,-d]])
        z=f.transfer(x)
        self.assertEqual(z,dict(same=1.,new_order=1.,new_noise=-1.,both_new=-1.,tied=1.))
        self.assertEqual(f.decompose(x)["repeatable"],-1.)
        self.assertEqual(f.transfer(np.ones_like(x),x)["same"],0.)
        self.assertEqual(f.cross_panels(np.stack([x,-x],axis=-1))["same"],-1.)
        m=np.ones_like(x)
        m[:,:,0]=5.
        self.assertEqual(f.transfer(m)["both_new"],3.)
        self.assertEqual(f.decompose(m)["repeatable"]*3,9.)
        with self.assertRaises(ValueError):
            f.decompose(m[:,:1])

    def test_withhold_dose_controls(self):
        z=[]
        for i in range(2):
            for j in range(2):
                slots={name:dict(success=96 if n==5 else 44+n,unsafe=n,reward=20.-n,actor_error=abs(n-5.))
                       for n,name in enumerate(f.NAMES)}
                for row in slots.values():
                    row["raw"]=[dict(result=dict(trials=48,scenario=100+case,
                        success=(row["success"]+case)//2,unsafe=(row["unsafe"]+case)//2)) for case in (0,1)]
                z.append(dict(future=i,order=j,choices=slots))
        d=dict(outcomes=z,cases=96,predicted_bin=0)
        r=f.analyse(d)
        self.assertAlmostEqual(r["repeat"]["success"]["same"],1.5*100/96)
        self.assertAlmostEqual(r["benefit"]["physical"]["success"],-4*100/96)
        self.assertAlmostEqual(r["repeat"]["actor_to_success"]["same"],1.5*100/96)
        z[0]["order"]=1
        with self.assertRaises(ValueError):
            f.analyse(d)
