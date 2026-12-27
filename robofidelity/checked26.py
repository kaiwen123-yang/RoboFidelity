"""Guarded Go2 action integrated into the historical learner. Full-action fallback preserves parent state."""
from __future__ import annotations
import copy
import ctypes as ct
import hashlib
import inspect
from pathlib import Path
import textwrap
import time
from types import MethodType

from tools.rf_pool import check,sha,read
from tools.rf_route22 import STATE
from robofidelity import value26

REPO=Path(__file__).resolve().parents[1]
MODES=("scalar","warp","serial","low_first","high_first")


def collision_pairs(links):
    def parent(b):
        return (b-1 if (b-1)%3 else 0) if b else -1
    return [(i,j) for i,a in enumerate(links) for j,b in enumerate(links)
            if i<j and a!=b and a!=parent(b) and b!=parent(a)]


def model_data(source):
    import numpy as np
    import mujoco as mj
    from p08 import v3_solver_test as fx
    from robofidelity import go2_fast
    check(sha(source)==STATE,"unverified model")
    m,_=fx.fixture_data(REPO/"assets/go2",mj)
    flat,link=go2_fast.constants(m)
    check(m.npair==m.nexclude==m.nsensor==m.neq==m.na==0 and m.ngeom==66 and m.nq==19 and
          len(link)==27 and np.allclose(m.geom_gap,0) and np.allclose(m.qpos0[7:],0),"model domain")
    with np.load(source,allow_pickle=False) as z:
        check(np.array_equal(flat,z["model"]) and np.array_equal(link,z["link"]),"model constants")
    feet=[m.geom(k).id for k in ("FL","FR","RL","RR")]
    body=[k for k in range(1,m.ngeom) if k not in feet and (m.geom_contype[k] or m.geom_conaffinity[k])]
    ids=np.asarray(body+feet)
    check(m.geom("floor").id==0 and len(ids)==31 and not m.geom_margin[feet].any(),"geometry order")
    welded=m.body_weldid[m.geom_bodyid[ids]]
    parents=m.body_weldid[m.body_parentid[welded]]
    pairs=[(i,j) for i,a in enumerate(welded) for j,b in enumerate(welded) if i<j and
           a!=b and parents[i]!=b and a!=parents[j]]
    check(pairs==collision_pairs([*link,3,6,9,12]) and len(pairs)==372,"collision pair coverage")
    return flat,link


class Solver:
    def __init__(self,lib,source,n):
        import torch as t
        check(n%512==0 and n>0,"complete policies")
        flat,link=model_data(source)
        self.lib=ct.CDLL(str(lib))
        self.lib.go2_gpu_model.restype=ct.c_void_p
        rc=ct.c_int()
        self.model=ct.c_void_p(self.lib.go2_gpu_model(ct.c_void_p(flat.ctypes.data),
                ct.c_void_p(link.ctypes.data),len(link),ct.byref(rc)))
        check(self.model.value and rc.value==0,"CUDA model")
        self.n=n
        self.side=t.cuda.Stream()
        self.tape=t.empty((100,12,n),device="cuda",dtype=t.float32)
        self.flags=t.empty(n,dtype=t.int32,device="cuda")
        self.it=t.empty_like(self.flags)
        self.clear=t.empty(n,dtype=t.float32,device="cuda")

    def run(self,mode,sub,x,feedback):
        import torch as t
        from tools.rf_route_mix22 import stream,pointers
        check(mode in MODES and sub.dtype==t.int32 and sub.shape==(self.n,) and sub.is_contiguous(),"request")
        check(all(q.dtype==t.float32 and q.is_cuda and q.is_contiguous() for q in (*x,*feedback)),
              "strided or wrong ABI")
        shapes=[(self.n,k) for k in (19,18,18,12)]+[(self.n,)]+[(10,self.n,k) for k in (2,2,4)]
        check([tuple(r.shape) for r in (*x,*feedback)]==shapes,"action ABI")
        order=None
        if mode not in ("warp", "scalar"):
            # Variable quotas cannot let a partner displace a world from its numerical path.
            order=(self.private_order(sub) if hasattr(self,"private_order")
                   else t.argsort(sub,descending=True,stable=True).int())
        def enqueue(k):
            code=self.lib.rf_checked26(self.model,self.n,k,ct.c_void_p(order.data_ptr()) if order is not None else None,
                     *pointers([sub,*x,*feedback,self.clear,self.it,self.tape,self.flags]),stream())
            check(code==0,f"checked kernel {code}")
        if mode in ("low_first","high_first"):
            main=t.cuda.current_stream()
            self.side.wait_stream(main)
            first=3 if mode=="low_first" else 4
            with t.cuda.stream(self.side):
                enqueue(first)
            enqueue(7-first)
            main.wait_stream(self.side)
            enqueue(5)
        else:
            enqueue(MODES.index(mode))
        invalid=~(t.isfinite(x[0]).all(1)&t.isfinite(x[1]).all(1)&t.isfinite(x[2]).all(1))
        for y in feedback:
            invalid|=~t.isfinite(y).all(2).all(0)
        invalid|=(self.it<0)|~t.isfinite(self.clear)
        self.flags.bitwise_or_(invalid.to(t.int32)*2)
        return self.flags


class Checked:
    """The general solver runs at the requested step, including a partial final fallback batch."""
    def __init__(self,p,backup,lib,source,route,rule,low_dt,fit=None):
        import torch as t
        from tools import rf_wide as wide
        self.n,self.route,self.rule=p.n,route,rule
        self.fit=fit
        self.npol=p.s
        self.fast=True
        self.cuda=True
        self.backup=backup
        self.low=round(2/low_dt)
        check(self.low in (2,4,5),"registered step")
        a=copy.copy(p.a)
        a.dt=low_dt
        self.general={10:backup}
        if rule!="high":
            self.general[self.low]=wide.Plant(backup.n,a,p.device)
        self.solver=Solver(lib,source,p.n)
        for k in ("lo","hi","jlo","jhi","neutral","scale","trunk","q0","v0"):
            setattr(self,k,getattr(backup,k))
        for k,v in backup.carry().items():
            setattr(self,k,t.zeros((p.n,*v.shape[1:]),device=p.device,dtype=v.dtype))
        self.over=t.zeros((p.n,),device=p.device,dtype=backup.over.dtype)
        self.q.copy_(self.q0)
        self.v.copy_(self.v0)
        self.xy,self.pos,self.trace=[t.empty((10,p.n,k),device=p.device) for k in (2,2,4)]
        self.sub=t.full((p.n,),10,dtype=t.int32,device=p.device)
        self.ledger=[]
        self.force_ids=[]
        self.pairs=[]
        self.capture=False
        self.pre=None

    def carry(self):
        return {k:getattr(self,k) for k in self.backup.carry()}

    def reset(self,done):
        self.q[done]=self.q0
        self.v[done]=self.v0
        self.warm[done]=0.
        self.time[done]=0.
        self.wrench[done]=0.
        self.u[done]=0.
        self.over[done]=0

    def choose(self,p,j,cmd,z,action):
        import torch as t
        rule=self.rule
        if rule in ("high","low"):
            self.sub.fill_(10 if rule=="high" else self.low)
        elif rule=="periodic":
            self.sub.fill_(10 if j%4==0 else self.low)
        else:
            if rule=="random":
                if j==0:
                    self.random=t.stack([t.rand((32,512),device=p.device,generator=t.Generator(device=p.device)
                                       .manual_seed(300000000+int(v["seed"])*10000+v["update"])) for v in p.slot])
                scores=self.random[:,j]
            else:
                ctrl=self.neutral+self.scale*action
                ctrl[:,::3]+=p.plan[:,6,None]
                features=value26.fields(self.q,self.v,ctrl.clamp(self.lo,self.hi),p.hist.hist,p.hist.last,
                        p.shape.held,cmd,p.clock,64,j,z.reshape(-1,12))
                scores=value26.rank(features,rule,self.fit).view(p.s,p.w)
            take=value26.select(scores)
            self.sub.copy_(t.where(take.reshape(-1),10,self.low))
        self.pre=self.sub.clone()

    def fallback(self,ids,backup,action,bias,down):
        import torch as t
        n=backup.n
        for picked in ids.split(n):
            size=len(picked)
            if size==0:
                continue
            backup.reset(t.ones(n,dtype=t.bool,device=picked.device))
            for name,value in backup.carry().items():
                value[:size].copy_(getattr(self,name).index_select(0,picked))
            def pad(x):
                y=x.new_zeros((n,*x.shape[1:]))
                y[:size].copy_(x.index_select(0,picked))
                return y
            backup.step(pad(action),pad(bias),pad(down))
            import mujoco_warp as mw
            soft=int(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)
            check(not bool((backup.over.long()&~soft).any()),"general fallback exceeded capacity")
            check(t.equal(backup.u[:size],self.u[picked]),"changed action in fallback")
            for dest,value in ((self.next_q,backup.q),(self.next_v,backup.v),(self.next_warm,backup.warm),
                               (self.over,backup.over)):
                dest.index_copy_(0,picked,value[:size])
            for dest,value in ((self.xy,backup.xy),(self.pos,backup.pos),(self.trace,backup.trace)):
                dest.index_copy_(1,picked,value[:,:size])

    def step(self,action,bias,down):
        import torch as t
        check(self.pre is not None,"pre-solve requests missing")
        goal=self.neutral+self.scale*action
        goal[:,::3]+=bias[:,None]
        self.u.copy_(goal.clamp(self.lo,self.hi))
        self.wrench[:,self.trunk,2]=-down
        self.over.zero_()
        self.next_q,self.next_v,self.next_warm=(v.clone() for v in (self.q,self.v,self.warm))
        route=self.route
        if self.rule in ("high","low","periodic") and route not in ("warp","scalar"):
            route="scalar"
        x=[self.next_q,self.next_v,self.next_warm,self.u,down.contiguous()]
        flags=self.solver.run(route,self.sub,x,[self.xy,self.pos,self.trace])
        if self.force_ids:
            flags[self.force_ids]=flags[self.force_ids]|16
        ids=t.nonzero(flags!=0).flatten()
        if len(ids):
            for sub,backup in self.general.items():
                self.fallback(ids[self.sub[ids]==sub],backup,action,bias,down)
        self.q.copy_(self.next_q)
        self.v.copy_(self.next_v)
        self.warm.copy_(self.next_warm)
        self.time+=.02 # The task is time autonomous. Use the logical action clock across different substeps.
        if self.capture:
            check(t.equal(self.pre,self.sub),"requests changed")
        self.ledger.append((self.pre,flags.clone(),self.solver.it.clone(),self.over.clone()))
        self.pre=None

    def audit(self):
        import torch as t
        from tools.rf_route_mix22 import signature
        req,flags,it,over=[t.stack(tensors) for tensors in zip(*self.ledger,strict=True)]
        self.ledger=[]
        check(req.shape==(32,self.n),"action count")
        high=(req==10).view(32,self.npol,512).sum(2)
        if self.rule=="periodic":
            check((high.sum(0)==8*512).all(),"periodic amount")
        elif getattr(self,"private_quota",None) is not None:
            check(self.private_quota.shape==(self.npol,) and
                  bool((high==self.private_quota[None,:]).all()),"variable private quota")
        else:
            check((high=={"high":512,"low":0}.get(self.rule,128)).all(),"private quota")
        return dict(request=[signature(v) for v in req.view(32,self.npol,512).unbind(1)],
                    flags=[signature(v) for v in flags.view(32,self.npol,512).unbind(1)],
                    high=int(high.sum()),general=int((flags!=0).sum()),
                    general_actions=int((flags!=0).any(1).sum()),
                    reasons={str(b):int(((flags&b)!=0).sum()) for b in (1,2,4,8,16)},
                    attempts=int(req.long().sum())*10,replayed=int(req[flags!=0].long().sum())*10,
                    iteration_sum=int(it.long().sum()),warnings=int((over!=0).sum()))


def attach(pool,lib,source,route,rule,low_dt,fit):
    from tools import rf_wide as wide
    # pool.sim is a 128-world fallback engine. It is replaced before filling the first private slot.
    pool.sim=Checked(pool,pool.sim,lib,source,route,rule,low_dt,fit)
    code=textwrap.dedent(inspect.getsource(wide.Pool.rollout))
    key="        s.step(act, self.plan[:, 6], self.plan[:, 5])"
    check(code.count(key)==1,"rollout changed")
    code=code.replace(key,"        s.choose(self, j, cmd, noise[j], act)\n"+key)
    namespace=dict(vars(wide))
    exec(compile(code,"<rf-checked26>","exec"),namespace)
    pool.rollout=MethodType(namespace["rollout"],pool)
    return hashlib.sha256(code.encode()).hexdigest()
