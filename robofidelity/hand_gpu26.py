"""Native LEAP Hand task on batched MJWarp, 50 ms motor clock. CPU control remains the judge."""
from __future__ import annotations

import os
import numpy as np
import torch as t

from robofidelity import dex26 as h
from robofidelity.platform26 import hand_model
from tools.rf_pool import check


class Device:
    def __init__(self,n,dt):
        import mujoco as mj
        import mujoco_warp as mw
        import warp as wp
        check(mj.__version__==mw.__version__=="4.2.0" and wp.__version__=="1.20.0","runtime pin")
        t.set_num_threads(1)
        wp.config.log_level=wp.LOG_WARNING
        wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
        wp.init()
        wp.set_device("cuda:0")
        t.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        t.backends.cuda.matmul.allow_tf32=False
        self.n,self.sub=n,round(50/dt)
        check(dt in (1.,2.,5.) and self.sub*dt==50,"control clock")
        self.device=t.device("cuda")
        self.wp,self.mw=wp,mw
        self.m=m=hand_model(dt)
        self.model=wm=mw.put_model(m)
        wm.opt.deterministic=mw.DeterminismType.CONSTRAINT
        self.soft=int(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)
        wm.opt.warn_overflow &= ~self.soft
        self.data=d=mw.make_data(m,nworld=n,nconmax=64,njmax=224)
        self.q,self.v,self.u,self.wrench,self.over,self.warm,self.time=[
            wp.to_torch(a) for a in (d.qpos,d.qvel,d.ctrl,d.xfrc_applied,d.overflow,d.qacc_warmstart,d.time)]
        self.mask_wp=wp.zeros(n,dtype=wp.bool)
        self.mask=wp.to_torch(self.mask_wp)
        self.cube=m.body("cube").id
        self.counts=t.zeros((n,3),device=self.device,dtype=t.long)
        self.mpos,self.mquat=wp.to_torch(d.mocap_pos),wp.to_torch(d.mocap_quat)
        self.pose=t.tensor(m.key("home").mpos.copy(),dtype=t.float32,device=self.device).reshape(1,3)
        # MJWarp stores the mocap quaternion as a vector. Use its actual reset convention below.
        self.rot=t.tensor(m.key("home").mquat.copy(),dtype=t.float32,device=self.device).reshape(1,4)
        self.q.copy_(t.as_tensor(m.key("home").qpos,device=self.device,dtype=t.float32))
        self.u.copy_(t.as_tensor(m.key("home").ctrl,device=self.device,dtype=t.float32))
        self.mpos.copy_(self.pose)
        for _ in range(2):
            mw.step(wm,d)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(self.sub):
                mw.step(wm,d)
        self.graph=cap.graph

    def reset(self,mask,q,v):
        self.mask.copy_(mask)
        self.mw.reset_data(self.model,self.data,self.mask_wp)
        self.q[mask]=q[mask]
        self.v[mask]=v[mask]
        self.wrench[mask]=0.
        self.mpos[mask]=self.pose
        self.mquat[mask]=self.rot

    def step(self,u,force):
        self.u.copy_(u)
        self.wrench[:,self.cube,:3]=force
        self.over.zero_()
        self.wp.capture_launch(self.graph)
        flags=self.over.long()
        self.counts[:,0]+=(flags&~self.soft)!=0
        self.counts[:,1]+=(flags&int(self.mw.OverflowType.ITERATIONS))!=0
        self.counts[:,2]+=(flags&int(self.mw.OverflowType.LS_ITERATIONS))!=0

    def diagnostics(self):
        return dict(zip(("capacity_or_invalid","iterations","line_search"),
                        self.counts.sum(0).cpu().tolist(),strict=True))


class ActiveScene(h.Scene):
    """Same physics, commands, falls and actions. Only change the training objective."""
    def advance(self,action):
        fields,angle,limit=super().advance(action)
        r,loss,timeout,success,yaw,off,effort,near,limited=fields
        live=(self.age>h.SETTLE)&~loss
        if self.task=="spin":
            speed=5.*yaw.clamp(-.45,.45)-.075*off
            r=t.where(live,speed-.01*effort-2*limit,0.)-4.*loss
        elif self.task=="reorient":
            # Remove the large reward for merely remaining centered. Reward closeness in angle as well.
            r+=t.where(live,.5*t.exp(-angle)-.05-.05*near,0.)
        else:
            raise ValueError("only motion tasks")
        return (r,*fields[1:]),angle,limit
