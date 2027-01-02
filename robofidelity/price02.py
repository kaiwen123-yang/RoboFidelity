"""Private three-update allocation with exact request conservation and measured price sensitivity."""
from __future__ import annotations

from contextlib import contextmanager
import math
from unittest.mock import patch

from robofidelity import credit02 as model, roll02, twin02
from tools.rf_pool import check

BASE=model.Credit
OPTIONS=(64,128,256)
METHODS=("cycle","lottery","value","priced","equal")
WARM=6
STOP=510


def penalty(times):
    """Excess whole-batch time of one high and two small quotas relative to three flat ones."""
    a,b,c=times
    check(all(t>0 and math.isfinite(t) for t in times),"clock units")
    return max(0.,(2*a+c-3*b)/(3*b))


def objective(history,bins,mask):
    """Cross product of the two remaining bias estimates. Negative estimates are not reliable gains."""
    import numpy as np
    check(bins.shape==mask.shape==(512,) and history.shape[:2]==(2,4),"strata and histories")
    weights=np.bincount(bins[~mask],minlength=4)/512
    remainder=(history*weights[None,:,None]).sum(1)
    return max(0.,float((remainder[0]*remainder[1]).sum()))


def select(mode,gain,expected_debit,scale,surcharge,seed):
    """Return the position of the 256 burst or -1 for a flat block. Never read the next update."""
    check(mode in METHODS and min(expected_debit,scale,surcharge)>=0 and
          all(math.isfinite(v) for v in (gain,expected_debit,scale,surcharge)),"net benefit")
    if mode=="equal":
        return -1
    if mode=="cycle":
        return 0
    if mode=="lottery":
        return model.key(seed,"position")%3
    hurdle=surcharge*scale if mode=="priced" else 0.
    return 0 if gain-2*expected_debit>hurdle else -1


def rule(mode,cost):
    check(mode in METHODS and math.isfinite(cost) and cost>=0,"allocation rule")
    class Budget(BASE):
        def __init__(self,n,k,d):
            super().__init__(n,k,d)
            check((n,k,d)==(512,128,12),"Go2 quota model")
            self.ticks=0
            self.position=-1
            self.mean_loss=0.
            self.mean_debit=0.
            self.histogram=[0,0,0]
            self.last_record=None
            self.current=128

        def decide(self,signal,seed,arm):
            import numpy as np
            check(arm=="signed" and self.ticks<4,"eight-action cadence")
            d=super().decide(signal,seed,arm)
            draw=np.random.default_rng(seed).permutation(512)
            check(np.array_equal(draw[:64],d.fine) and np.array_equal(draw[64:256],d.low),
                  "randomization changed")
            free=draw[256:]
            if d.used_estimate:
                free=free[np.argsort(-d.scores[d.bins[free]],kind="stable")]
            def mask(k):
                a=np.zeros(512,dtype=bool)
                a[d.fine]=True
                a[free[:k-64]]=True
                return a
            check(np.array_equal(mask(128),d.mask),"flat reference")
            u=self.updates
            if self.ticks==0:
                loss=[objective(self.history,d.bins,mask(k)) for k in OPTIONS]
                gain=loss[1]-loss[2]
                debit=max(0.,loss[0]-loss[1])
                scale=loss[1]+2*self.mean_loss
                if WARM<=u<STOP:
                    if u%3==0:
                        self.position=select(mode,gain,self.mean_debit,scale,cost,seed)
                    self.current=(128 if self.position<0 else 256 if self.position==u%3 else 64)
                else:
                    self.current=128
                    self.position=-1
                self.last_record=[u,self.current,self.position,*loss,gain,self.mean_debit,scale,cost]
                # Only previous windows set the hurdle for this decision.
                self.mean_debit=.875*self.mean_debit+.125*debit
                self.mean_loss=.875*self.mean_loss+.125*loss[1]
                self.histogram[OPTIONS.index(self.current)]+=1
            self.ticks+=1
            d.mask=mask(self.current)
            check(d.mask.sum()==self.current and d.mask[d.fine].all() and not d.mask[d.low].any(),
                  "fixed probes")
            return d

        def commit(self,moment):
            check(self.ticks==4,"must close the full 32 actions")
            self.ticks=0
            super().commit(moment)
            if self.updates%3==0 or self.updates>=STOP:
                check(sum(k*n for k,n in zip(OPTIONS,self.histogram,strict=True))==128*self.updates,
                      "private accounting")

        def state(self):
            check(self.ticks==0,"save only at a PPO barrier")
            return dict(**super().state(),mode=mode,cost=cost,position=self.position,quota=self.current,
                        mean_loss=self.mean_loss,mean_debit=self.mean_debit,
                        histogram=self.histogram.copy(),last=self.last_record)

        @classmethod
        def restore(cls,x):
            z=super().restore(x)
            check(x["mode"]==mode and x["cost"]==cost and sum(x["histogram"])==x["updates"],
                  "estimator provenance")
            z.position=x["position"]
            z.current=x["quota"]
            z.mean_loss=x["mean_loss"]
            z.mean_debit=x["mean_debit"]
            z.histogram=x["histogram"].copy()
            z.last_record=x["last"]
            return z

    return Budget


class Allocation(twin02.Twin):
    """Use the paired eight-tick estimator. Change only the number of exploitation assignments."""
    def __init__(self,mode,cost):
        super().__init__("paired")
        self.mode=mode
        self.cost=cost
        self.history={}

    def factory(self,book,optimize=None):
        owner=self
        base=super().factory(book,optimize)
        class Variable(base):
            def choose(self,p,j,cmd,z,action):
                super().choose(p,j,cmd,z,action)
                if j==0:
                    cur=[]
                    for seed,tick in self.identities:
                        v=book.state[seed]
                        records=owner.history.setdefault(seed,[])
                        check(tick==len(records) and v.last_record[0]==tick,"private ledger")
                        records.append(v.last_record)
                        cur.append(v.current)
                    self.private_quota=self.tt.as_tensor(cur,device=p.device,dtype=self.tt.long)
        return Variable

    @contextmanager
    def install(self):
        with patch.object(model,"Credit",rule(self.mode,self.cost)),patch.object(roll02,"controller",self.factory),\
                patch.object(roll02,"horizon_scores",self.labels):
            yield self

    def totals(self,count):
        check(len(self.history)==24 and all(len(v)==count for v in self.history.values()),"records")
        for records in self.history.values():
            check(sum(row[1] for row in records)==128*count,"nominal request budget")
        check(self.shadows==count*24*4*64 and self.active is None,"additional work")
        return dict(probes=self.shadows,extra_substeps=self.shadows*20,replays=self.replays,
                    warnings=self.over,device_s=self.seconds,updates=self.history,diagnostics=self.diagnostics,
                    fields=["u","quota","position","loss64","loss128","loss256","gain","debit","scale","price"])
