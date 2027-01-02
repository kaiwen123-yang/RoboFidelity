from pathlib import Path
import tempfile
import unittest

from robofidelity import credit02 as method, roll02
from tools import rf_online02 as runs

try:
    import numpy as np
except ImportError:
    np=None


class OnlineTest(unittest.TestCase):
    def test_budget(self):
        for name,block in runs.BLOCK.items():
            plan=runs.design(name,"plan")
            covered=set()
            for k,j in plan.items():
                self.assertTrue(set(j.get("needs",[])+j.get("after",[]))<=covered)
                covered.add(k)
                if j["kind"]=="train":
                    self.assertEqual(j["seeds"],list(runs.control.NEW[block]))
                    self.assertIn("gate-"+k,j["needs"])
                    self.assertEqual(j["interval"],runs.CYCLE[name])
                    self.assertEqual(j["updates"],512)
                    self.assertEqual([plan[key]["step"] for key in plan[k+"-report"]["needs"][1:]],
                                     list(runs.STEPS))
            self.assertEqual(list(plan)[-1],"report")

    @unittest.skipIf(np is None,"optional NumPy")
    def test_replay_and_migration(self):
        # Replay after reordering the same identities. Tied observations matter for the stable rule.
        for arm in method.ARMS:
            for h in (8,32):
                book=roll02.Book([101,102],arm,h)
                history={str(s):[] for s in book.ids}
                rng=np.random.default_rng(18)
                for u in range(6):
                    batch=[(s,u) for s in (book.ids if u<3 else book.ids[::-1])]
                    if u==3:
                        state=book.remove(101)
                        with self.assertRaises(ValueError):
                            book.restore(101,state,u+1)
                        book.restore(101,state,u)
                    slices=32//h
                    x=rng.integers(0,8,(slices,2,512)).astype("f4")
                    choices=[[book.action(s,u,k*h,x[k,i]) for i,(s,_) in enumerate(batch)] for k in range(slices)]
                    y=rng.normal(size=(2,slices,512,12))
                    book.update(batch,x,choices,y)
                    for i,(s,_) in enumerate(batch):
                        high=np.stack([row[i].mask for row in choices])
                        solver=np.where(np.repeat(high,h,axis=0),10,2).astype("<i4")
                        history[str(s)].append({"request":roll02.fingerprint(solver)})
                with tempfile.TemporaryDirectory() as s:
                    p=Path(s)/"record.npz"
                    r=book.export(p,history)
                    self.assertEqual(r["paused"],[[101,3]])
                    self.assertEqual(r["decisions"],2*6*slices)
                    history["101"][3]["request"]="mismatch"
                    with self.assertRaises(ValueError):
                        book.export(p,history)

    @unittest.skipIf(np is None,"optional NumPy")
    def test_truncated_moments(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("torch required to compare both numerical paths")
        rng=np.random.default_rng(43)
        noise=t.tensor(rng.normal(size=(32,2,512,12)),dtype=t.float32)
        values=[t.tensor(rng.normal(size=(2,32,512)),dtype=t.float32) for _ in range(3)]
        terminal=t.tensor(rng.random((2,32,512))<.01)
        end=terminal | t.tensor(rng.random((2,32,512))<.01)
        fields=[values[0],values[1],terminal,end,values[2]]
        for h in (1,8,32):
            z=roll02.horizon_scores(t,noise,[None]*3+fields,h)
            for i in (0,1):
                ref=np.stack([method.contribution(noise[j:j+h,i],*(a[i,j:j+h] for a in fields))
                              for j in range(0,32,h)])
                np.testing.assert_allclose(z[i],ref,rtol=2.e-12,atol=2.e-12)
