"""Match the action, world state and noise on two randomized probes; never feed probes to PPO."""
from __future__ import annotations

import copy
from contextlib import contextmanager
import time
from unittest.mock import patch

from robofidelity import credit02, trigger27
from tools.rf_pool import check

RULES={"paired":"signed","independent":"signed","negative":"reverse",
       "neutral":"random","conservative":"stable"}
ORIGINAL=credit02.Credit
DISPATCH=trigger27.dispatch


def variance(bins,fine,low,nf,nc):
    """Exact trace of conditional covariance over simple random partitions, not across seeds."""
    import numpy as np
    n=len(bins)
    check(0<nf and 0<nc and nf+nc<=n and n>1 and fine.shape==low.shape and len(fine)==n and
          np.array_equal(np.bincount(bins,minlength=4),np.full(4,n//4)), "finite population")
    coding=4*np.eye(4)[bins,:,None]
    a,b=[coding*x[:,None,:] for x in (fine,low)]
    def scatter(x):
        return float(np.square(x-x.mean(0)).sum()/(n-1))
    d=scatter(a-b)
    split=scatter(a)/nf+scatter(b)/nc-d/n
    paired=d*(1/nf-1/n)
    check(split>=-1e-9 and paired>=0,"negative variance")
    return dict(paired=paired,independent=max(0.,split),target_energy=float(((a-b).mean(0)**2).sum()))


def difference(bins,ids,fine,coarse):
    """HT per-stratum mean of paired differences. Each probe is uniformly drawn without replacement."""
    import numpy as np
    n=len(bins)
    check(np.array_equal(np.bincount(bins,minlength=4),np.full(4,n//4)) and len(ids)>0
          and len(set(ids))==len(ids) and min(ids)>=0 and max(ids)<n,"uniform sample")
    check(fine.shape==coarse.shape and fine.ndim==2 and len(fine)==len(ids)
          and np.isfinite(fine).all() and np.isfinite(coarse).all(),"paired output")
    z=np.zeros((4,fine.shape[1]),dtype=float)
    np.add.at(z,bins[ids],(fine-coarse)*(4./len(ids)))
    return z


class Probes:
    def __init__(self,method,guard=False,census=()):
        check(method in RULES,"experiment")
        self.method=method
        self.guard=guard
        self.active=False
        self.latest=None
        self.samples=[]
        self.elapsed=0.
        self.ticks=0
        self.checked=0
        self.history=[]
        self.census=tuple(census)
        self.full=[]
        self.audit_s=0.

    def derived(self):
        owner=self
        class Matched(ORIGINAL):
            def decide(self,signal,seed,arm):
                d=super().decide(signal,seed,arm)
                if owner.active:
                    check(owner.latest is None,"a second choice overwrote the first one")
                    owner.latest=d
                return d

            def observe(self, samples):
                z=owner.estimate(samples)
                self.commit(z)
                return z
        return Matched

    def copy_state(self,d):
        import numpy as np
        state=np.empty(self.width,dtype=np.float64)
        self.mj.mj_getState(self.env.m,d,state,self.spec)
        return state

    def alternate(self,saved,plant,ids,ctrl,push):
        for data,i in zip(plant.d,ids,strict=True):
            self.mj.mj_resetData(plant.m,data)
            self.mj.mj_setState(plant.m,data,saved[i],self.spec)
        plant.step(ctrl[ids],push[ids])

    def feedback(self,plant,ids):
        task=copy.copy(self.l.task)
        task.plant=copy.copy(self.env)
        task.plant.q=self.env.q.clone()
        task.plant.v=self.env.v.clone()
        task.plant.q[ids]=plant.q
        task.plant.v[ids]=plant.v
        task.age=self.l.task.age.clone()
        r,term,timeout,_,_=task.feedback()
        boot=self.l.critic(task.observe()).flatten()
        return r[ids],term[ids],(term|timeout)[ids],boot[ids]

    def step(self,control,force):
        tick=len(self.l.window)-1
        if tick%8:
            self.base(control,force)
            return
        tic=time.perf_counter()
        saved=[self.copy_state(d) for d in self.env.d]
        self.elapsed+=time.perf_counter()-tic
        self.base(control,force)
        tic=time.perf_counter()
        choice=self.latest
        check(choice is not None and len(choice.fine)==2,"uniform fine sample")
        ids=choice.fine.tolist()
        self.latest=None
        check(all(choice.mask[i] for i in ids) and tick==8*len(self.samples),"probe clock")
        self.alternate(saved,self.low,ids,control,force)
        if self.guard:
            import numpy as np
            self.alternate(saved,self.high,ids,control,force)
            for pos,i in enumerate(ids):
                high=np.empty(self.width,dtype=np.float64)
                self.mj.mj_getState(self.high.m,self.high.d[pos],high,self.spec)
                check(np.array_equal(high,self.copy_state(self.env.d[i])),"copied high branch differs")
                self.checked+=1
        # Feedback only increments the private age. Keep the original model, task and buffers untouched.
        self.samples.append((choice,*self.feedback(self.low,ids)))
        self.ticks+=2
        self.elapsed+=time.perf_counter()-tic
        if self.l.update+1 in self.census:
            tic=time.perf_counter()
            all_ids=list(range(16))
            x,raw,_,v=self.l.window[-1]
            z=(raw-self.l.actor(x))/.4
            potential=[]
            for alt in self.full_plants:
                self.alternate(saved,alt,all_ids,control,force)
                r,term,done,boot=self.feedback(alt,all_ids)
                check_ids=choice.fine if alt.ms==1 else choice.low
                check(self.t.equal(alt.q[check_ids],self.env.q[check_ids]) and
                      self.t.equal(alt.v[check_ids],self.env.v[check_ids]),"census control")
                potential.append(credit02.contribution(z[None],v[None],r[None],term[None],done[None],boot[None]))
            self.full.append(dict(update=self.l.update+1,tick=tick,
                **variance(choice.bins,*potential,len(choice.fine),len(choice.low))))
            self.audit_s+=time.perf_counter()-tic

    def estimate(self,observed):
        import numpy as np
        t=self.t
        tic=time.perf_counter()
        check(len(self.samples)==len(observed)==4 and len(self.l.window)==32, "complete rollout")
        obs,raw,_,v,r,done,term,boot=map(t.stack,zip(*self.l.window,strict=True))
        e=(raw-self.l.actor(obs))/.4
        paired=[]
        split=[]
        geometry=[]
        for i,((d,lo,f,end,y), (chosen,_)) in enumerate(zip(self.samples,observed,strict=True)):
            check(d is chosen,"probe must be taken on selected worlds")
            ix=slice(8*i,8*i+1)
            ids=d.fine
            a=credit02.contribution(e[ix],v[ix],r[ix],term[ix],done[ix],boot[ix])
            b=credit02.contribution(e[ix][:,ids],v[ix][:,ids],lo[None],f[None],end[None],y[None])
            paired.append(difference(d.bins,ids,a[ids],b))
            split.append(credit02.contrast(a,d.bins,ids,d.low))
            geometry.append([float((a[ids]**2).sum()),float((b**2).sum()),float((a[ids]*b).sum()),
                             float(((a[ids]-b)**2).sum()),int((term[ix][0,ids]!=f).sum())])
        p,s=np.mean(paired,0),np.mean(split,0)
        self.history.append([*np.sum(geometry,axis=0).tolist(),float((p*p).sum()),float((s*s).sum())])
        self.samples.clear()
        self.elapsed+=time.perf_counter()-tic
        return s if self.method=="independent" else p

    @contextmanager
    def dispatch(self,lib,learner,method,models):
        self.l=learner
        self.env=learner.task.plant
        self.t=lib.t
        self.mj=lib.mj
        self.spec=self.mj.mjtState.mjSTATE_INTEGRATION
        self.width=self.mj.mj_stateSize(self.env.m,self.spec)
        self.low=lib.Native(learner.task.robot,2,2)
        self.high=lib.Native(learner.task.robot,2,1) if self.guard else None
        self.full_plants=[lib.Native(learner.task.robot,16,k) for k in (1,2)] if self.census else []
        check(self.mj.mj_stateSize(self.low.m,self.spec)==self.width and self.env.n==16, "geometry")
        with DISPATCH(lib,learner,method,models) as work:
            self.base=self.env.step
            self.active=True
            try:
                with patch.object(self.env,"step",self.step):
                    yield work
            finally:
                self.active=False
        check(not self.samples and self.latest is None and self.ticks==learner.update*8,
              "uncounted probe or interrupted update")

    @contextmanager
    def install(self):
        with patch.object(credit02,"Credit",self.derived()),patch.object(trigger27,"dispatch",self.dispatch):
            yield self

    def describe(self):
        import numpy as np
        total=np.sum(self.history,axis=0)
        a,b,c,d,disagree,p,s=total.tolist()
        return dict(probes=self.ticks,extra_steps=10*self.ticks,probe_s=self.elapsed,matched_high=self.checked,
                    census_steps=16*30*len(self.full),census_s=self.audit_s,census=self.full,
                    high_energy=a,low_energy=b,product=c,residual_energy=d,changed_termination=int(disagree),
                    paired_squared_norm=p,independent_squared_norm=s,
                    energy_ratio=p/s if s else None,alignment=c/(a*b)**.5 if a*b else None)
