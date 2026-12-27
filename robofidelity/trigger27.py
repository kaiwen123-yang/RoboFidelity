"""Reassign four G1 or Franka worlds at an eight-action boundary, keeping full PPO and its clock."""
from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import patch
import time

from tools.rf_pool import check
from robofidelity import transfer27 as base

STEP = 8
HORIZON = 32
METHODS = ("local8","refresh","coins","inverse","warning","motion")
LEARNED = ("local8","inverse","refresh")


def padded_label(lo, hi):
    """Keep rho=127/511. Contributions outside this intervention are set to zero for this local proxy."""
    import numpy as np
    check(lo.shape==hi.shape and lo.ndim==3 and lo.shape[:2]==(STEP,16), "eight-step contribution")
    def pad(z):
        return np.pad(z,((0,HORIZON-STEP),(0,0),(0,0)))
    return _original_label(pad(lo),pad(hi))


_original_label = base.label


def short_window(lib,pool,l,probe=False,check_reference=False):
    """Only the frozen offline fork uses the shorter horizon and its own truncated GAE."""
    check(lib.ROLL==base.ROLL==HORIZON and len(l.window)==0, "normal training clock")
    with patch.object(lib,"ROLL",STEP), patch.object(base,"ROLL",STEP), patch.object(base,"label",padded_label):
        data,info = base.label_window(lib,pool,l,probe=probe,sensitivity=check_reference)
    check(not l.window and base.ROLL==lib.ROLL==HORIZON, "restore clock")
    return data,info


def boundary(robot, observed):
    """Kinematic control, independent of learned labels, simulator internals and future perturbations."""
    import numpy as np
    check(robot in ("panda","g1") and observed.shape==(16,103 if robot=="g1" else 42) and
          not observed[:,-2:].any() and np.isfinite(observed).all(), "current observations only")
    q = observed[:,:36 if robot=="g1" else 16]/4
    if robot=="g1":
        future = q[:,:2]+.16*4*observed[:,36:38]
        return -np.abs(np.linalg.norm(future,axis=1)-.2)/.2
    clock = np.rint(80*observed[:,-3])
    offset = np.abs(q[:,9:11]).max(1)
    # q contains displacement from pickup. Later priority is proximity to 7 cm of upward travel.
    return np.where(clock<16,1+np.exp(-np.abs(offset-.024)/.006), -np.abs(q[:,11]-.07)/.07)


def choose(method,robot,seed,update,tick,observation=None,action=None,fit=None):
    import numpy as np
    check(tick in range(0,HORIZON,STEP) and method in METHODS and update>=0, "clock or method")
    if method=="coins":
        # The first block exactly shares the random arm of transfer27; subsequent ranks use independent draws.
        rng=np.random.default_rng(29000000000+seed*1024+update)
        rank=rng.random((tick//STEP+1,base.WORLD))[-1]
    elif method=="warning":
        rank=boundary(robot,observation.detach().double().numpy())
    else:
        x,risk=base.prediction_input(robot,observation,action)
        if method=="motion":
            rank=risk
        else:
            check(fit is not None,"score model")
            rank=base.predict(fit,x)[:,1]
            if method=="inverse":
                rank=-rank
    check(rank.shape==(base.WORLD,) and np.isfinite(rank).all(),"finite private scores")
    mask=np.zeros(base.WORLD, dtype=np.bool_)
    mask[np.argsort(-rank,kind="stable")[:base.QUOTA]]=True
    return mask


@contextmanager
def dispatch(lib, learner, method, models, freeze=False):
    """No crossing of update boundaries. Exactly one physical world is integrated for each request."""
    import numpy as np
    task=learner.task
    env=task.plant
    check(method in METHODS and env.n==16 and env.ms==1 and abs(env.m.opt.timestep-.001)<1e-12
          and lib.ROLL==base.ROLL==HORIZON, "native cohort")
    meta=dict(actions=0,fine=0,steps=0,rank_s=0.,physics_s=0.,selections=0,changes=0)
    selected=bytearray()
    meta["raw"]=selected
    original=env.m.opt.timestep
    high=None
    def step(u,force):
        nonlocal high
        tick=(meta["actions"]//16)%HORIZON
        if tick==0 or (not freeze and tick%STEP==0):
            start=time.perf_counter()
            check(len(learner.window)==tick+1, "before physics")
            obs,raw=learner.window[-1][:2]
            model=models[base.age(learner.update)] if method in LEARNED else None
            mask=choose(method,task.robot,task.seed,learner.update,tick,obs,raw,model)
            if tick:
                meta["changes"]+=int((mask!=high).sum())
            high=mask
            meta["selections"]+=1
            meta["rank_s"]+=time.perf_counter()-start
        selected.extend(np.packbits(high,bitorder="little").tobytes())
        begin=time.perf_counter()
        ctrl,push=u.numpy(),force.numpy()
        for i,d in enumerate(env.d):
            sub=20 if high[i] else 10
            env.m.opt.timestep=.02/sub
            d.ctrl[:]=ctrl[i]
            if task.robot=="g1":
                d.xfrc_applied[1,:2]=push[i]
            lib.mj.mj_step(env.m,d,nstep=sub)
            check(not any(w.number for w in d.warning),"step warning")
        env.m.opt.timestep=original
        env.q.copy_(lib.t.from_numpy(np.stack([d.qpos for d in env.d])))
        env.v.copy_(lib.t.from_numpy(np.stack([d.qvel for d in env.d])))
        meta["physics_s"]+=time.perf_counter()-begin
        meta["actions"]+=env.n
        meta["fine"]+=int(high.sum())
        meta["steps"]+=10*(env.n+int(high.sum()))
    try:
        with patch.object(env,"step",step):
            yield meta
        check(meta["actions"]==4*meta["fine"] and 2*meta["steps"]==25*meta["actions"]
              and len(selected)*8==meta["actions"], "physical budget")
    finally:
        env.m.opt.timestep=original


def audit(blob, updates, seed=None):
    import numpy as np
    check(len(blob)==updates*64, "private trace length")
    z=np.unpackbits(np.frombuffer(blob,dtype=np.uint8),bitorder="little").reshape(updates,4,8,16)
    check((z==z[:,:,:1]).all() and (z.sum(3)==4).all(), "four choices every eight actions")
    if seed is not None:
        for i in range(updates):
            for j in range(4):
                check(np.array_equal(z[i,j,0],choose("coins","",seed,i,8*j)), "private random stream")
    return dict(reassignments=int((z[:,1:,0]!=z[:,:-1,0]).sum()),
                exposure=np.bincount(z[:,:,0].sum(1).astype(int).flatten(),minlength=5).tolist())
