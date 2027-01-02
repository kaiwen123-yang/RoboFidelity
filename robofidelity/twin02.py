"""Matched fine-to-coarse probes for the fresh Go2 cohort. No probe is a PPO training sample."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import inspect
import time
from types import SimpleNamespace
from unittest.mock import patch

from robofidelity import roll02,router27
from tools.rf_pool import check

BASE=roll02.controller
RULES={"neutral":"random","paired":"signed","split":"signed","inverse":"reverse","guarded":"stable"}


def scoring(wide):
    """Use the *exact* rollout reward and bootstrap expressions, on a disjoint temporary view."""
    code=inspect.getsource(wide.Pool.rollout)
    lines=code.splitlines()
    a=lines.index("            q, v = s.q, s.v")
    b=lines.index('            boot = self.bank.run("critic", self.lanes(after)).reshape(-1)')
    check(a<b and all(z.startswith("            ") for z in lines[a:b+1]),"frozen task")
    # The original command, action and old value are shared, only the realized physics differs.
    body="\n".join(z[8:] for z in lines[a:b+1])
    script="def evaluate(self,s,cmd,act):\n"+body+"\n    return r,term,done,boot,sick\n"
    ns=dict(vars(wide))
    exec(compile(script,"<rf-twin02-reward>","exec"),ns)
    return ns["evaluate"]


def fork(pool,actual,probe,ids):
    """Preserve all original tensor widths, including the fixed eight-policy critic tiles."""
    tmp=copy.copy(pool)
    tmp.sim=copy.copy(actual)
    for k in ("q","v","xy","trace"):
        x=getattr(actual,k).clone()
        if probe is not None:
            x.index_copy_(1 if k in ("xy","trace") else 0,ids,getattr(probe,k))
        setattr(tmp.sim,k,x)
    for k in ("clock","phase","heading","gyro","ref","last"):
        setattr(tmp,k,getattr(pool,k).clone())
    tmp.hist=copy.copy(pool.hist)
    tmp.hist.hist=pool.hist.hist.clone()
    tmp.hist.last=pool.hist.last.clone()
    tmp.shape=copy.copy(pool.shape)
    tmp.shape.held=pool.shape.held.clone()
    return tmp


def td(t,noise,old,r,term,boot):
    # Identical horizon-one target on both paths. Only the estimation signal is clipped.
    diff=r.double()+.99*boot.double()*(~term)-old.double()
    return noise.double()*diff.clamp(-10.,10.)[...,None]


class Twin:
    def __init__(self,name):
        check(name in RULES,"registered probe")
        self.name=name
        self.active=None
        self.seconds=0.
        self.shadows=0
        self.replays=0
        self.over=0
        self.diagnostics=[]

    def factory(self,book,optimize=None):
        owner=self
        parent=BASE(book,optimize)
        class Probed(parent):
            def __init__(self,pool,backup,lib,source,route,rule,low_dt,fit,**kw):
                from tools import rf_wide
                super().__init__(pool,backup,lib,source,route,rule,low_dt,fit,**kw)
                check(pool.s%8==0 and book.interval in (8,32) and book.arm==RULES[owner.name],
                      "complete probe tiles")
                aux=SimpleNamespace(s=pool.s//8,n=pool.s*64,device=pool.device,a=pool.a)
                self.shadow=router27.Router(aux,backup,lib,source,"scalar","low",1.,None,
                                             backend="overlap",setting="seven",profile="small")
                self.shadow.sub.fill_(2)
                self.parent_pool=pool
                self.rhs=scoring(rf_wide)
                self.held=[]
                self.at=None
                self.streams=[]

            def choose(self,p,j,cmd,z,action):
                super().choose(p,j,cmd,z,action)
                if j%book.interval:
                    self.at=None
                    return
                import numpy as np
                check(self.at is None and p is self.parent_pool,"unconsumed fork")
                if j==0:
                    check(not self.held,"unconsumed probe")
                    owner.active=self
                t=self.tt
                a=t.cuda.Event(enable_timing=True)
                a.record()
                selected=np.stack([q.fine for q in self.decisions[-1]])
                index=selected+512*np.arange(p.s)[:,None]
                ids=t.from_numpy(index.reshape(-1)).to(p.device)
                check(index.shape==(p.s,64) and bool((self.sub[ids]==10).all()),"random fine probes")
                for k,dst in self.shadow.carry().items():
                    dst.copy_(getattr(self,k).index_select(0,ids))
                self.shadow.pre=self.shadow.sub.clone()
                self.shadow.step(action.index_select(0,ids),p.plan[:,6].index_select(0,ids),
                                 p.plan[:,5].index_select(0,ids))
                req,flags,it,over=self.shadow.ledger.pop()
                check(not self.shadow.ledger and not self.shadow.queued and bool((req==2).all()),
                      "probe boundary")
                owner.shadows+=len(ids)
                owner.replays+=int((flags!=0).sum())
                owner.over+=int((over!=0).sum())
                self.shadow.solver.log.clear()
                self.shadow.calls.clear()
                b=t.cuda.Event(enable_timing=True)
                b.record()
                self.streams.append((a,b))
                self.at=(j,ids,cmd)

            def step(self,action,bias,down):
                super().step(action,bias,down)
                if self.at is None:
                    return
                j,ids,cmd=self.at
                t=self.tt
                a=t.cuda.Event(enable_timing=True)
                a.record()
                temp=fork(self.parent_pool,self,self.shadow,ids)
                values=self.rhs(temp,temp.sim,cmd,action)
                check(not bool(values[-1].any()),"nonfinite auxiliary state")
                self.held.append((j,ids,values[:-1]))
                b=t.cuda.Event(enable_timing=True)
                b.record()
                self.streams.append((a,b))
                self.at=None

            def audit(self):
                check(self.at is None and not self.held and len(self.streams)==64//book.interval,
                      "unfinished probe")
                report=super().audit()
                t=self.tt
                t.cuda.synchronize()
                measured=sum(a.elapsed_time(b) for a,b in self.streams)/1000.
                self.streams.clear()
                owner.seconds+=measured
                return dict(**report,probe_device_s=measured)
        return Probed

    def labels(self,t,noise,batch,interval):
        sim=self.active
        check(sim is not None and len(sim.held)==32//interval,"matching interventions")
        values=[]
        totals=[]
        for l,(j,ids,counter) in enumerate(sim.held):
            check(j==l*interval and len(ids)*8==sim.n,"probe timing")
            actual=[z[:,j].reshape(-1) for z in batch[4:8]]
            old=batch[3][:,j].reshape(-1)
            untouched=t.ones_like(old,dtype=t.bool)
            untouched[ids]=False
            check(all(t.equal(x[untouched],y[untouched]) for x,y in zip(actual,counter,strict=True)),
                  "shadow changed an unrelated reward, termination, reset or bootstrap")
            z=noise[j].reshape(-1,12)
            a=td(t,z,old,actual[0],actual[1],actual[3])
            c=td(t,z,old,counter[0],counter[1],counter[3])
            delta=a-c
            # Non-probe rows are bitwise unchanged. In the paired arm the estimator on
            # the contrast is 4/f sum(delta[fine]), since all randomized low rows are zero.
            check(t.isfinite(delta).all().item() and bool((delta[untouched]==0).all()),"invalid probe")
            values.append((a if self.name=="split" else delta).view(-1,512,12))
            totals.append(t.stack([(a[ids]**2).sum(),(c[ids]**2).sum(),(delta[ids]**2).sum(),
                                   (actual[1][ids]!=counter[1][ids]).sum().double()]))
        self.diagnostics.append(t.stack(totals).sum(0).cpu().tolist())
        sim.held.clear()
        self.active=None
        return t.stack(values,1).cpu().numpy()

    @contextmanager
    def install(self):
        with patch.object(roll02,"controller",self.factory),patch.object(roll02,"horizon_scores",self.labels):
            yield self

    def summarize(self,n,h):
        check(self.shadows==n*24*(32//h)*64 and self.active is None and len(self.diagnostics)==n,
              "recorded probe cost")
        return dict(probes=self.shadows,extra_substeps=self.shadows*20,replays=self.replays,
                    warnings=self.over,device_s=self.seconds,columns=["fine2","coarse2","difference2","term_delta"],
                    per_update=self.diagnostics)
