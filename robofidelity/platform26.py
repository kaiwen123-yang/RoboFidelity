"""Development-only native residual control and multibody diagnostics. No real hardware."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np


def standing(m):
    """Static support of the nominal pose, equal vertical forces under the two feet."""
    import mujoco as mj
    d=mj.MjData(m)
    mj.mj_resetDataKeyframe(m,d,m.key("home").id)
    mj.mj_forward(m,d)
    com=d.subtree_com[1].copy()
    total=-m.body_mass.sum()*m.opt.gravity[2]
    tau=d.qfrc_bias.copy()
    for side in ("left","right"):
        y=d.site(side+"_foot").xpos[1]+com[1]
        jac=np.empty((3,m.nv))
        mj.mj_jac(m,d,jac,None,np.array([com[0],y,0.]),m.body(side+"_ankle_roll_link").id)
        tau-=jac[2]*.5*total
    if np.linalg.norm(tau[:6])>=1e-8 or not np.array_equal(m.actuator_trnid[:,0],np.arange(1,30)):
        raise ValueError("support convention")
    return tau[6:]/m.actuator_gainprm[:,0]


def residual(gain=8.,damping=1.5,ff=True,load=125.,offset=.030):
    from tools.rf_verify26 import calibration
    from robofidelity import cross22 as lib
    t=lib.t
    original=calibration()
    class Task(original):
        def __init__(self,*args):
            super().__init__(*args)
            if self.robot=="g1":
                self.static=t.as_tensor(standing(self.m),dtype=t.float32,device=self.device)
        def observe(self):
            x=super().observe()
            if self.robot=="g1":
                x[:,-2:]=0. # No latent push command, including during and after the push.
            return x
        def starts(self,mask):
            q,v=super().starts(mask)
            if self.robot=="g1":
                self.kick[mask]*=load/65.
            else:
                q[:,9:11]=self.home[9:11]+(q[:,9:11]-self.home[9:11])*(offset/.024)
            return q,v
        def control(self,a):
            u,f=super().control(a)
            if self.robot=="g1":
                q,v=self.plant.q[self.sl],self.plant.v[self.sl]
                shift=gain*q[:,:2]+damping*v[:,:2]
                correction=t.stack((shift[:,0],-shift[:,1]),1).clamp(-.4,.4)
                if ff:
                    u+=self.static
                u[:,4:6]+=correction
                u[:,10:12]+=correction
            return u.clamp(self.lo,self.hi),f
    return Task


def hand_model(dt):
    import mujoco as mj
    base=Path(__file__).resolve().parents[1]/"data/hand26"
    for name,rec in json.loads((base/"manifest.json").read_bytes())["files"].items():
        if hashlib.sha256((base/name).read_bytes()).hexdigest()!=rec["local"]:
            raise ValueError("changed hand asset "+name)
    m=mj.MjModel.from_xml_path(str(base/"scene_mjx_cube.xml"))
    if (m.nq,m.nv,m.nu,m.nmesh,m.nexclude)!=(23,22,16,0,30):
        raise ValueError("hand geometry")
    m.opt.timestep=dt*.001
    m.opt.iterations=50
    m.opt.ls_iterations=30
    m.opt.tolerance=1e-9
    m.opt.jacobian=mj.mjtJacobian.mjJAC_DENSE
    return m


def contact_groups(m,d):
    """Conservative finger graph. Group all rows in a contact and count inter-finger constraints."""
    cube=m.geom("cube").id
    contact=0
    tips=set()
    joined=set()
    for pair in d.contact.geom:
        a,b=map(int,pair)
        names=[m.geom(k).name for k in (a,b)]
        if cube in (a,b):
            contact+=1
            for name in names:
                if name in ("th_tip","if_tip","rf_tip","mf_tip"):
                    tips.add(name)
        arms=[]
        for k in (a,b):
            body=m.body(m.geom_bodyid[k]).name
            arms.append(body[:2] if body[:3] in ("if_","mf_","rf_","th_") else "")
        if all(arms) and arms[0]!=arms[1]:
            joined.add(tuple(sorted(arms)))
    return contact,len(tips),sorted(joined)


def holding_case(dt,seed,mode):
    import mujoco as mj
    rng=np.random.default_rng(seed)
    m=hand_model(dt)
    d=mj.MjData(m)
    cube=m.body("cube").id
    factor=rng.uniform(.7,1.3)
    m.body_mass[cube]*=factor
    m.body_inertia[cube]*=factor
    friction=rng.uniform(.25,.95)
    m.geom_friction[m.geom("cube").id,0]=friction
    mj.mj_setConst(m,d)
    mj.mj_resetDataKeyframe(m,d,m.key("home").id)
    d.qpos[16:18]+=rng.uniform(-.006,.006,2)
    angle=float(rng.uniform(0,2*np.pi))
    strength=float(rng.uniform(.5,4.0))
    impulse=np.array([np.cos(angle),np.sin(angle)])*strength
    mj.mj_forward(m,d)
    initial=d.qpos.copy()
    home=d.ctrl.copy()
    if mode=="open":
        d.ctrl[:]=np.clip(0.,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
    elif mode=="flex":
        d.ctrl[:]=np.clip(home+.15,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
    elif mode!="home":
        raise ValueError(mode)
    sub=round(10/dt)
    if abs(sub*dt-10)>1e-9:
        raise ValueError("feedback clock")
    traces=[]
    tick=time.perf_counter()
    for j in range(200):
        d.xfrc_applied[cube,:2]=impulse if 70<=j<75 else 0.
        mj.mj_step(m,d,nstep=sub)
        if any(z.number for z in d.warning) or not (np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all()):
            raise ValueError(f"hand divergence, seed {seed} step {j}")
        # Contact arrays belong to the last internal solve. Force a fresh collision and constraint
        # evaluation on a separate data instance for mutually aligned geometry observations.
        if j==0:
            obs=mj.MjData(m)
        obs.qpos[:]=d.qpos
        obs.qvel[:]=d.qvel
        obs.ctrl[:]=d.ctrl
        obs.mocap_pos[:]=d.mocap_pos
        obs.mocap_quat[:]=d.mocap_quat
        obs.qacc_warmstart[:]=d.qacc_warmstart
        obs.xfrc_applied[:]=d.xfrc_applied
        mj.mj_forward(m,obs)
        pos=d.qpos[16:19]
        dist=float(np.linalg.norm(pos-obs.site("grasp_site").xpos))
        nc,tips,joined=contact_groups(m,obs)
        limits=m.jnt_range[:16]
        violation=max(0.,float(np.max(limits[:,0]-d.qpos[:16])),float(np.max(d.qpos[:16]-limits[:,1])))
        traces.append([j+1,*pos.tolist(),*d.qpos[19:].tolist(),dist,nc,tips,len(joined),
                       int(obs.ncon),int(obs.nefc),int(d.solver_niter[0]),violation])
    runtime=time.perf_counter()-tick
    x=np.asarray(traces)
    drop=(x[:,3]<-.10)|(x[:,8]>.135)
    good=(x[-20:,3]>-.03)&(x[-20:,8]<=.08)&(x[-20:,9]>0)
    return dict(seed=seed,dt=dt,mode=mode,initial=initial.tolist(),mass=float(m.body_mass[cube]),
                friction=float(friction),push=impulse.tolist(),steps=200*sub,diagnostic_s=runtime,
                held=bool(good.all() and not drop.any()),dropped=bool(drop.any()),
                first_drop=int(np.argmax(drop)+1) if drop.any() else None,
                two_tip_end=bool((x[-20:,10]>=2).all()),coupled_frames=int((x[:,11]>0).sum()),
                max_contacts=int(x[:,12].max()),max_constraints=int(x[:,13].max()),
                limit_frames=int((x[:,15]>0).sum()),limit_max_rad=float(x[:,15].max()),trace=traces)
