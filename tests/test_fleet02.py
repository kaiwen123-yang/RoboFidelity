"""The six roles share tiles, never a model owner or a sampling seed namespace."""
from __future__ import annotations

from collections import Counter
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import time
import tempfile
import unittest

from robofidelity import fleet02 as batch
from tools import rf_fleet02 as screen, rf_fleetlong02 as confirm

try:
    import numpy as np
except ImportError:
    np=None


class SixJobs(unittest.TestCase):
    def test_true_work_and_capacity(self):
        for n in (12,64,512):
            for mode,width in batch.SIZES.items():
                seen=[]
                for turn in (1,2):
                    clocks=Counter()
                    parts=batch.schedule(mode,turn,n)
                    for owners,amount in parts:
                        self.assertLessEqual(len(owners),width)
                        self.assertEqual(len(owners)%8,0)
                        for owner in owners:
                            clocks[batch.identity(owner)]+=amount
                    self.assertEqual(clocks,Counter({(a,s):n for a in batch.RULES for s in batch.SEEDS}))
                    seen.append(parts)
                self.assertNotEqual(*seen)
        with self.assertRaises(ValueError):
            batch.identity(batch.SEEDS[0])

    def test_gates_check_work_with_no_fastest_order_cherry_pick(self):
        def pair(a,b,valid=True):
            return [dict(work=144,eligible=valid,seconds_measured=s) for s in (a,b)]
        times=dict(serial=pair(100.,100.),two=pair(86.,96.),three=pair(90.,92.),
                   six=pair(51.,55.,False),waves=pair(85.,98.),refill=pair(77.,88.))
        winner,valid=screen.choose(times)
        self.assertEqual((winner,set(valid)),("refill",{"three","refill"}))
        times["refill"][1]["work"]=120
        with self.assertRaisesRegex(ValueError,"unequal"):
            screen.choose(times)
        self.assertEqual(screen.choose({"refill":pair(20.,25.)}),(None,{}))

    def test_both_sequences_and_48_independent_judges(self):
        inputs={name:"hash" for name in screen.BARRIERS}
        plans=screen.design(inputs),confirm.design("fp")
        for p in plans:
            order=set()
            for k,j in p.items():
                self.assertTrue(set(j.get("after",[])+j.get("needs",[]))<=order)
                order.add(k)
        first,full=plans
        self.assertEqual(set(first["compile"]["needs"]),{"end-"+k for k in inputs})
        self.assertIn("end-pipeline02",first)
        self.assertIn("end-bsolo02",first)
        self.assertTrue(all("selection" in j["needs"] for k,j in first.items() if k.startswith("confirm-")))
        self.assertEqual([j["mode"] for k,j in first.items() if k.startswith("screen-2")],
                         list(batch.SIZES)[::-1])
        self.assertEqual(len([j for j in full.values() if j["kind"]=="judge"]),48)
        for a in batch.RULES:
            tests=[v for v in full.values() if v["kind"]=="judge" and v["rule"]==a]
            self.assertEqual([z["step"] for z in tests],list(confirm.STEPS))
            self.assertTrue(all(z["python"]=="py40" and "align" in z["needs"] for z in tests))
        self.assertEqual(len(plans[1]["report"]["after"]),len(plans[1])-1)

    def test_full_result_never_pools_incomplete_delivery(self):
        def signed_record(root,k):
            if k=="compile":
                return dict(complete_meter=True,screening_process_s=130.,seconds=2.)
            if k=="full":
                return dict(mode="six",seconds=3600.)
            return dict(complete_at_s=10000.,serial_own_wall_s=2200.,serial_own_training_s=1000.,
                        serial_own_t6_s=2110.,t6_s=None if k=="signed-report" else 9000.,
                        counts={},n=4 if k=="signed-report" else 8,retained=4)
        with patch.object(confirm,"receipt",signed_record),patch.object(confirm,"read",return_value={"state":"done"}):
            result=confirm.aggregate(Path("fleetlong02"),confirm.design("xy")["report"])
            self.assertEqual(result["serial_sum_s"],13200.)
            self.assertEqual(result["full_with_screening_s"],10132.)
            self.assertFalse(result["all_reached_six"])
            self.assertIsNone(result["each_target_at_s"])
            self.assertIsNone(result["formal_speedup"])
        with patch.object(confirm,"read",return_value={"state":"blocked"}):
            result=confirm.aggregate(Path("fleetlong02"),confirm.design("xy")["report"])
            self.assertFalse(result["eligible"])
            self.assertNotIn("whole_work_saving",result)

    @unittest.skipIf(np is None,"numeric equivalence")
    def test_two_orders_match_the_original_private_controller(self):
        from robofidelity import roll02
        state=batch.Owners()
        s=batch.SEEDS[0]
        ids=[batch.token(a,s) for a in batch.RULES]
        old={a:roll02.Book([s],a,32) for a in batch.RULES}
        rng=np.random.default_rng(328)
        for u in range(10):
            labels=ids if u%2==0 else ids[::-1]
            signals=rng.normal(size=(len(ids),512)).astype("f4")
            values=rng.normal(size=(len(ids),1,512,12))
            decisions=[state.action(label,u,0,signals[i]) for i,label in enumerate(labels)]
            for i,alias in enumerate(labels):
                a,_=batch.identity(alias)
                row=old[a].action(s,u,0,signals[i])
                self.assertEqual(decisions[i].random_seed,row.random_seed)
                self.assertTrue(np.array_equal(row.mask,decisions[i].mask))
                old[a].update([(s,u)],[signals[i:i+1]],[[row]],values[i:i+1])
            state.update([(label,u) for label in labels],[signals],[decisions],values)
            for label in ids:
                self.assertEqual(state.state_for(label).state(),old[batch.identity(label)[0]].state[s].state())
            if u==5:
                save=state.suspend(ids[1])
                with self.assertRaises(ValueError):
                    state.resume(ids[0],save,u+1)
                state.resume(ids[1],save,u+1)
        self.assertEqual(len({id(state.state_for(x)) for x in ids}),6)


@unittest.skipUnless(importlib.util.find_spec("torch") and np is not None,"Torch CPU state exercise on D54")
class Refill(unittest.TestCase):
    def test_real_tensor_migration_and_midpoint_replacement(self):
        import torch as t
        t.set_num_threads(1)
        runs=batch.schedule("refill",2,12)
        n,w=96,512
        p=SimpleNamespace(s=n,w=w,n=n*w,a=SimpleNamespace(dt=.2),slot=[None]*n,
            line=list(runs[0][0]),sync=time.perf_counter,gen=[t.Generator() for _ in range(n)],
            STATE=("age",),index=t.arange(w).repeat(n),seed=t.zeros(n*w,dtype=t.long),age=t.zeros(n*w),
            hist=SimpleNamespace(hist=t.zeros((2,n*w)),last=t.zeros(n*w)),
            shape=SimpleNamespace(held=t.zeros(n*w)),prior=t.zeros(n*w,dtype=t.bool),boot_obs=t.zeros(n*w,3),
            bank=SimpleNamespace(step=t.zeros(n,dtype=t.long),p=[t.zeros(n,5)],m=[t.zeros(n,5)],v=[t.zeros(n,5)]),
            sim=SimpleNamespace(q=t.zeros(n*w),trace=t.zeros(2,n*w),xy=t.zeros(2,n*w),pos=t.zeros(2,n*w)))
        p.sim.carry=lambda:dict(q=p.sim.q)
        def fill(i):
            s=p.line.pop(0)
            self.assertIn(s,batch.SEEDS)
            p.slot[i]=dict(seed=s,folder=p.out/str(s),update=0)
            p.seed[i*w:(i+1)*w]=s
            p.bank.step[i]=0
            p.gen[i].manual_seed(s)
        p.fill=fill
        manager=batch.Owners()
        def advance(i,label,u):
            self.assertEqual(p.slot[i]["seed"],label)
            p.slot[i]["update"]=u
            p.bank.step[i]=32*u
            p.bank.p[0][i].fill_(label%10000)
            p.bank.m[0][i].fill_(label//batch.SPACE)
            p.bank.v[0][i].fill_(u)
            p.sim.q[i*w:(i+1)*w].fill_(label//batch.SPACE)
            p.age[i*w:(i+1)*w].fill_(u)
            p.gen[i].manual_seed(label)
            a,s=batch.identity(label)
            b=manager.books[a]
            while b.state[s].updates<u:
                b.requests[s].append(None)
                b.state[s].commit(np.full((4,12),label//batch.SPACE))
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            p.out=root/"workers"
            for pos,label in enumerate(runs[0][0]):
                batch.fill(root,p,pos,{})
                advance(pos,label,6)
            frozen=[(manager.state_for(label).state(),p.gen[i].get_state().clone())
                    for i,label in enumerate(runs[0][0][:48])]
            move=batch.Migration(root/"departure.pt")
            move.move(p,manager,root,dict(updates=12),runs[1][0],1)
            for i,label in enumerate(runs[1][0]):
                advance(i,label,6 if i<48 else 12)
            move.move(p,manager,root,dict(updates=12),runs[2][0],2)
            for i,label in enumerate(runs[2][0][48:],48):
                self.assertEqual(manager.state_for(label).state(),frozen[i-48][0])
                self.assertTrue(t.equal(p.gen[i].get_state(),frozen[i-48][1]))
                self.assertEqual(p.bank.step[i].item(),192)
                self.assertEqual(p.bank.v[0][i,0].item(),6)
                self.assertEqual(p.bank.m[0][i,0].item(),label//batch.SPACE)
                self.assertEqual(p.sim.q[i*w].item(),label//batch.SPACE)
                self.assertTrue(bool((p.seed[i*w:(i+1)*w]==batch.identity(label)[1]).all()))
                self.assertEqual(p.slot[i]["update"],6)
            self.assertTrue(move.path.is_file())
