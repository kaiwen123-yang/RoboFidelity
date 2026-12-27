"""Matched one-step replay, with the protected CUDA solver on either tier or both.

Only a timing diagnostic. The admitted inputs have a quarter of the worlds in the fine tier.
The other tier can execute directly on a distinct, full-capacity 4.2.0 plant.
"""
from __future__ import annotations

import copy
import ctypes as ct
import hashlib
from contextlib import contextmanager
from unittest.mock import patch

from robofidelity import router27
from tools.rf_pool import check

PROFILES={"narrow":(64,128,256,512)}
HALF={"fine":10,"coarse":2}
MODES=("general","small","fine","two","coarse","narrow")
SENSORS=("xy","pos","trace")
FIELDS=("q","v","u","wrench","warm","time","over",*SENSORS,"flags")


def cycle(modes, index, reverse=False):
    """Each method appears equally often in every position over a complete rotation."""
    check(len(set(modes))==len(modes) and modes and isinstance(index,int) and index>=0, "order")
    n=len(modes)
    offsets=[0]+[(j+1)//2 if j%2 else -(j//2) for j in range(1,n)]
    row=[modes[(index+x)%n] for x in offsets]
    return row[::-1] if reverse else row


def signature(values):
    """Raw bitwise digest, keyed by tensor field, shape and dtype."""
    h=hashlib.sha256()
    for k,x in sorted(values.items()):
        h.update(str((k,tuple(x.shape),str(x.dtype))).encode())
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


def restore(s,frame):
    for k,dst in s.carry().items():
        dst.copy_(frame[k])
    s.sub.copy_(frame["sub"])
    s.pre=s.sub.clone()
    s.over.zero_()
    s.queued.clear()
    s.ledger.clear()
    s.calls.clear()
    if s.solver is not None:
        s.solver.log.clear()


def capture(s,action,bias,down):
    import torch as t
    check(s.pre is not None and t.equal(s.pre,s.sub) and s.n%512==0,"missing plan")
    w=s.sub.reshape(-1,512)
    check(bool(((w==2)|(w==10)).all()) and bool(((w==10).sum(1)==128).all()),"one quarter per actor")
    return {k:v.detach().clone() for k,v in dict(**s.carry(),sub=s.sub,action=action,bias=bias,down=down).items()}


def outcome(s):
    return {k:v.detach().clone() for k,v in dict(**s.carry(),over=s.over,xy=s.xy,pos=s.pos,
                                                 trace=s.trace,flags=s.ledger[-1][1]).items()}


def mismatch(a,b):
    """First changed field and tensor element, including signed zero."""
    import torch as t
    check(set(a)==set(b)==set(FIELDS), "signal coverage")
    for k in FIELDS:
        x,y=a[k],b[k]
        check(x.dtype==y.dtype and x.shape==y.shape,"signal type")
        p,q=(z.contiguous().view(t.uint8).reshape(-1) for z in (x,y))
        if not t.equal(p,q):
            i=int((p!=q).nonzero()[0,0].item())//x.element_size()
            return dict(field=k,index=i,expected_sha=signature({k:x}),actual_sha=signature({k:y}))
    return None


def splice(a,b,sub,mode):
    """Independent oracle from two complete executions on the same input, never used by the solver."""
    import torch as t
    check(mode in HALF and set(a)==set(b)==set(FIELDS),"oracle arms")
    keep=sub==HALF[mode]
    result={}
    for k in FIELDS:
        axis=1 if k in SENSORS else 0
        shape=[1]*a[k].ndim
        shape[axis]=len(keep)
        check(a[k].shape==b[k].shape and a[k].shape[axis]==len(keep),"world axis")
        result[k]=t.where(keep.view(shape),a[k],b[k])
    return result


def provision(p):
    """Add two read-only capacity choices to the existing 128/512 replay implementation."""
    import torch as t
    from tools import rf_wide
    s=p.sim
    check(s.profile=="two" and s.setting=="strict" and s.backend=="overlap", "strict topology")
    for k,bank in s.resources.items():
        check(set(bank)=={128,512} and k in (2,10), "existing capacities")
        for n in (64,256):
            args=copy.copy(p.a)
            args.dt=2./k
            g=rf_wide.Plant(n,args,p.device)
            check(g.sub==k and g.n==n,"replay capacity")
            bank[n]=(g,t.ones(n,dtype=t.bool,device=p.device))


@contextmanager
def profiles():
    with patch.dict(router27.PROFILES,PROFILES):
        yield


def invoke(sol,mode,order,sub,carriers,feedback):
    """The same registered ABI and same launch groups as the frozen protected path."""
    from tools.rf_route_mix22 import pointers,stream
    check(mode in (3,4,5),"protected launch")
    code=sol.lib.rf_checked26(sol.model,sol.n,mode,ct.c_void_p(order.data_ptr()),
        *pointers([sub,*carriers,*feedback,sol.clear,sol.it,sol.tape,sol.flags]),stream())
    check(code==0,"protected launch failed "+str(code))


def solve_one_tier(s,selected,order,down):
    import torch as t
    # The guard kernel skips entries with negative iteration count, before accessing their tape.
    # Inactive rows are written by the ordinary engine on a disjoint stream.
    sol=s.solver
    n=s.n
    check(n==sol.n and n%512==0 and selected in (10,2),"private width")
    carriers=[s.next_q,s.next_v,s.next_warm,s.u,down.contiguous()]
    feedback=[s.xy,s.pos,s.trace]
    check(all(v.is_cuda and v.is_contiguous() and v.dtype==t.float32 for v in (*carriers,*feedback))
          and s.sub.dtype==t.int32 and s.sub.is_contiguous() and order.dtype==t.int32 and
          order.is_contiguous() and order.shape==s.sub.shape==(n,), "ABI")
    check([tuple(v.shape) for v in (*carriers,*feedback)]==
          [(n,19),(n,18),(n,18),(n,12),(n,),(10,n,2),(10,n,2),(10,n,4)],"shape")
    sol.it.fill_(-1)
    sol.flags.zero_()
    sol.peak.zero_()
    sol.reached.zero_()
    sol.clear.zero_()
    invoke(sol,4 if selected==10 else 3,order,s.sub,carriers,feedback)
    invoke(sol,5,order,s.sub,carriers,feedback)
    # Read only active destinations until the side stream has joined.
    ids=(order[:n//4] if selected==10 else order[n//4:]).long()
    bad=(sol.it.index_select(0,ids)<0)|~t.isfinite(sol.clear.index_select(0,ids))
    for tensor in carriers[:3]:
        bad|=~t.isfinite(tensor.index_select(0,ids)).all(1)
    for tensor in feedback:
        bad|=~t.isfinite(tensor.index_select(1,ids)).all(2).all(0)
    z=sol.flags.index_select(0,ids).bitwise_or(bad.to(t.int32)*2)
    flags=t.full_like(sol.flags,32)
    flags.index_copy_(0,ids,z)
    return flags


def hybrid(s,ordinary,action,bias,down,mode):
    """Run one protected tier and the complementary full ordinary tier. Both read the same pre-action state."""
    import torch as t
    keep=HALF[mode]
    other=2 if keep==10 else 10
    goal=s.neutral+s.scale*action
    goal[:,::3]+=bias[:,None]
    s.u.copy_(goal.clamp(s.lo,s.hi))
    s.wrench[:,s.trunk,2]=-down
    s.over.zero_()
    s.next_q,s.next_v,s.next_warm=(v.clone() for v in (s.q,s.v,s.warm))
    order=t.argsort(s.sub,descending=True,stable=True).int()
    other_ids=(order[:s.n//4] if other==10 else order[s.n//4:]).long()
    plant=ordinary.general[other]
    check(plant.sub==other and plant.n==len(other_ids),"ordinary capacity")
    s.padding[other]=ordinary.padding[other]
    main=t.cuda.current_stream()
    s.branch.wait_stream(main)
    with t.cuda.stream(s.branch),plant.wp.ScopedStream(s.wp_branch,sync_enter=False,sync_exit=False):
        issues=s._run(other_ids,plant,action,bias,down)
    flags=solve_one_tier(s,keep,order,down)
    ids=t.nonzero((flags!=0)&(s.sub==keep)).flatten()
    if s.force_ids:
        forced=t.as_tensor(s.force_ids,device=s.sub.device)
        check(bool((s.sub[forced]==keep).all()),"injected outside protected tier")
        flags[forced]=flags[forced]|16
        ids=t.nonzero((flags!=0)&(s.sub==keep)).flatten()
    cap=router27.dispatch_capacity(len(ids),PROFILES["narrow"])
    fallback,pad=s.resources[keep][cap]
    s.padding[keep]=pad
    issues.extend(s._run(ids,fallback,action,bias,down))
    main.wait_stream(s.branch)
    check(not bool(t.stack(issues).any()),"generic overflow or changed targets")
    s.calls.extend(((other,len(other_ids),plant.n),(keep,len(ids),cap)))
    s.q.copy_(s.next_q)
    s.v.copy_(s.next_v)
    s.warm.copy_(s.next_warm)
    s.time+=.02
    s.ledger.append((s.pre,flags,s.solver.it.clone(),s.over.clone()))
    s.pre=None


def execute(mode,solver,ordinary,frame,clock,force=()):
    import torch as t
    check(mode in MODES,"unknown mode")
    s=ordinary if mode=="general" else solver
    restore(s,frame)
    if s is solver:
        s.profile=mode if mode not in HALF else "narrow"
    s.force_ids=list(force)
    # The frozen request is established before the stopwatch. No plan or control can be rewritten.
    action,bias,down=(frame[k] for k in ("action","bias","down"))
    start=clock()
    if mode in HALF:
        hybrid(s,ordinary,action,bias,down,mode)
    else:
        s.step(action,bias,down)
    elapsed=clock()-start
    check(len(s.ledger)==1 and not s.queued and elapsed>0 and t.equal(s.ledger[0][0],frame["sub"]),
          "step did not consume the exact requests")
    out=outcome(s)
    check(all(bool(t.isfinite(v).all()) for v in out.values()),"nonfinite output")
    mask=out["flags"]
    if mode in HALF:
        check(bool(((mask==32)==(frame["sub"]!=HALF[mode])).all()),"unprotected world lost")
    if force:
        check(int(((mask&16)!=0).sum())==len(force),"injected count")
    calls=list(s.calls)
    check(sum(v for k,v,b in calls)==int((mask!=0).sum()),"incomplete replay")
    requests=sum(n for k,n,b in calls)
    launches=sum((n+b-1)//b for k,n,b in calls)
    capacity=sum(((n+b-1)//b)*b for k,n,b in calls)
    padded=sum(((n+b-1)//b)*b*k*10 for k,n,b in calls)
    active=sum(n*k*10 for k,n,b in calls)
    check(0<=requests<=capacity and active<=padded,"accounting")
    return out,dict(elapsed=elapsed,slots=capacity,invocations=launches,ordinary_worlds=requests,
                    requested_ordinary_steps=active,capacity_steps=padded,
                    cap_hits=int(((mask&4)!=0).sum()),warnings=int((out["over"]!=0).sum()))
