"""LEAP Hand. Simulation-only PPO with full-state observations and a separate native judge."""
from __future__ import annotations

import hashlib
import math
import numpy as np
import torch as t
from torch import nn

from robofidelity.platform26 import hand_model
from tools.rf_pool import check

TASKS=("hold","spin","reorient")
HORIZON=100
DT=.05
ACTION=16
ROLLOUT=32
OBS=16+16+16+3+4+3+3+3+2
STD=.45
SCALE=.56
GOAL=.20
SETTLE=6
FEATURES=("reward","lost","timeout","goal","yaw","offaxis","effort","near","limited")


def multiply(a,b):
    w,x=a[...,:1],a[...,1:]
    v,y=b[...,:1],b[...,1:]
    return t.cat((w*v-(x*y).sum(-1,keepdim=True),w*y+v*x+t.linalg.cross(x,y)),dim=-1)


def error(target,current):
    """Shortest world-frame rotation vector. Antipodal target quaternions represent the same rotation."""
    q=multiply(target,t.cat((current[:,:1],-current[:,1:]),1))
    q=t.where(q[:,:1]<0,-q,q)
    v=q[:,1:]
    n=v.norm(dim=1,keepdim=True)
    return v*(2*t.atan2(n,q[:,:1])/n.clamp_min(1.e-10))


def quaternion(rotation):
    h=rotation.norm(dim=1,keepdim=True)/2
    return t.cat((h.cos(),.5*t.sinc(h/math.pi)*rotation),1)


def sample_quaternion(z):
    return z/z.norm(dim=-1,keepdim=True).clamp_min(1e-9)


def digest(state):
    h=hashlib.sha256()
    for k,x in sorted(state.items()):
        h.update(k.encode())
        h.update(str((x.dtype,tuple(x.shape))).encode())
        h.update(x.detach().contiguous().cpu().numpy().tobytes())
    return h.hexdigest()


class Native:
    """MuJoCo CPU reference. The observation, reward and PPO code also accept a CUDA plant."""
    def __init__(self,n,dt,audit=False):
        import mujoco as mj
        self.mj=mj
        self.device=t.device("cpu")
        self.m=m=hand_model(dt)
        self.n,self.sub=n,round(50/dt)
        check(abs(dt*self.sub-50)<1e-8,"motor clock")
        self.ds=[mj.MjData(m) for _ in range(n)]
        self.q=t.empty(n,23)
        self.v=t.empty(n,22)
        self.cube=m.body("cube").id
        self.geom=m.geom("cube").id
        self.tips={m.geom(k+"_tip").id:1<<i for i,k in enumerate(("if","mf","rf","th"))}
        self.ids={int(g) for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name not in ("goal","cube","world")}
        self.audit=audit
        self.touch=t.zeros(n,dtype=t.long)
        self.support=t.zeros(n,dtype=t.bool)
        self.warnings=0

    def reset(self,mask,q,v):
        for i in np.flatnonzero(mask.numpy()):
            d=self.ds[i]
            self.mj.mj_resetDataKeyframe(self.m,d,self.m.key("home").id)
            d.qpos[:]=q[i].numpy()
            d.qvel[:]=v[i].numpy()
        self.q[mask]=q[mask]
        self.v[mask]=v[mask]

    def step(self,action,push):
        u=action.numpy()
        f=push.numpy()
        bits=[]
        support=[]
        for i,d in enumerate(self.ds):
            d.ctrl[:]=u[i]
            d.xfrc_applied[self.cube,:3]=f[i]
            self.mj.mj_step(self.m,d,nstep=self.sub)
            if any(w.number for w in d.warning):
                self.warnings+=1
                raise ValueError(f"native warning world {i}")
            if self.audit:
                contacts={int(b if a==self.geom else a) for a,b in d.contact.geom if self.geom in (a,b)}
                bits.append(sum(self.tips.get(g,0) for g in contacts))
                support.append(bool(self.ids&contacts))
        self.q.copy_(t.from_numpy(np.stack([d.qpos for d in self.ds])))
        self.v.copy_(t.from_numpy(np.stack([d.qvel for d in self.ds])))
        if self.audit:
            self.touch.copy_(t.tensor(bits))
            self.support.copy_(t.tensor(support))


class Scene:
    def __init__(self,plant,task,seed,training):
        n,m,dev=plant.n,plant.m,plant.device
        check(task in TASKS and m.nu==16,"task")
        self.p,self.task,self.seed,self.training=plant,task,seed,training
        self.n,self.dev=n,dev
        make=lambda q:t.as_tensor(np.array(q,copy=True),device=dev,dtype=t.float32)
        self.home=make(m.key("home").qpos)
        self.grasp=make([.11,0.,.03])
        self.neutral=make(m.key("home").ctrl)+.15
        self.lower,self.upper=make(m.actuator_ctrlrange.T)
        self.jlo,self.jhi=make(m.jnt_range[:16].T)
        self.index=t.arange(n,device=dev)
        self.episode=t.full((n,),-1,device=dev,dtype=t.long)
        self.age=t.zeros_like(self.episode)
        self.hold=t.zeros_like(self.episode)
        self.goal_id=t.zeros_like(self.episode)
        self.last=t.zeros((n,ACTION),device=dev)
        self.targets=t.empty(n,36,4,device=dev)
        self.push=t.zeros(n,3,device=dev)
        self.start_push=t.zeros_like(self.episode)
        self.reset(t.ones(n,device=dev,dtype=t.bool))

    def reset(self,mask):
        # Counter-based scenarios keyed by physical world and episode. No coupling on reset.
        self.episode[mask]+=1
        self.age[mask]=0
        self.hold[mask]=0
        self.last[mask]=0.
        self.goal_id[mask]=0
        i=(self.index+1)*8191+self.seed*107+(self.episode+1)*65537
        k=t.arange(192,device=self.dev)
        z=(i[:,None]*997+k*8191)&0xffffffff
        for _ in range(2):
            z=((z^(z>>16))*0x45d9f3b)&0xffffffff
        u=((z^(z>>16))&0xffffff).float()/(1<<23)-1
        q=self.home.repeat(self.n,1)
        q[:,:16]=(q[:,:16]+.035*u[:,:16]).clamp(self.jlo,self.jhi)
        q[:,16:18]+=.006*u[:,16:18]
        q[:,19:]=multiply(quaternion(.12*u[:,18:21]),q[:,19:])
        vel=t.zeros(self.n,22,device=self.dev)
        vel[:,:16]=.02*u[:,21:37]
        angle=math.pi*u[:,37]
        force=(u[:,38]+1)*(.5*(10 if self.task=="hold" else 3))+1.
        kick=t.stack((force*angle.cos(),force*angle.sin(),t.zeros_like(force)),1)
        self.push[mask]=kick[mask]
        self.start_push[mask]=(14+5*(1+u[mask,39])).long()
        # Shoemake uniform rotations. Training also has a near-goal curriculum, never used by the judge.
        a=((u[:,40:184].reshape(self.n,36,4)+1)*.5).clamp(1e-7,1-1e-7)
        s=a[:,:,0].sqrt()
        c=(1-a[:,:,0]).sqrt()
        b=2*math.pi*a[:,:,1]
        d=2*math.pi*a[:,:,2]
        goals=t.stack((s*d.cos(),c*b.sin(),c*b.cos(),s*d.sin()),2)
        if self.training and self.task=="reorient":
            near=sample_quaternion(u[:,40:184].reshape(self.n,36,4))[:,:,:3]
            near=quaternion(near.reshape(-1,3)*1.05).view(self.n,36,4)
            near=multiply(near,q[:,None,19:].expand(-1,36,-1))
            goals=t.where(a[:,:,3:4]<.45,near,goals)
        self.targets[mask]=goals[mask]
        self.p.reset(mask,q,vel)

    def target(self):
        return self.targets[self.index,self.goal_id.clamp(max=35)]

    def observe(self):
        q,v=self.p.q,self.p.v
        phase=self.age*(2*math.pi/20.)
        command=t.zeros((self.n,3),device=self.dev)
        if self.task=="reorient":
            command=error(self.target(),q[:,19:])
        if self.task=="spin":
            command[:,2]=1.
        x=t.cat(((q[:,:16]-self.neutral)*2,(v[:,:16]*.1).clamp(-3,3),self.last,
            (q[:,16:19]-self.grasp)*15,q[:,19:],v[:,16:19].clamp(-4,4),
            (v[:,19:]*.1).clamp(-3,3),command,phase.sin()[:,None],phase.cos()[:,None]),1)
        check(x.shape==(self.n,OBS),"state dimensions")
        return x

    def advance(self,action):
        a=t.where((self.age<SETTLE)[:,None],0.,action)
        old=self.p.q[:,19:].clone()
        before=error(self.target(),old).norm(dim=1)
        u=(self.neutral+SCALE*a).clamp(self.lower,self.upper)
        pulse=(self.age==self.start_push).float()-(self.age==self.start_push+50).float()
        self.p.step(u,self.push*pulse[:,None])
        q,v=self.p.q,self.p.v
        check(bool(t.isfinite(q).all()&t.isfinite(v).all()),"invalid dynamics")
        self.age+=1
        distance=(q[:,16:19]-self.grasp).norm(dim=1)
        lost=(q[:,18]<-.05)|(distance>.135)
        outside=t.maximum(self.jlo-q[:,:16],q[:,:16]-self.jhi).amax(1).clamp_min(0.)
        limited=outside>0.
        valid=(self.age>SETTLE)&~lost
        rot=error(q[:,19:],old)
        yaw=rot[:,2]
        off=rot[:,:2].norm(dim=1)
        near=t.exp(-700*distance.square())
        effort=(a-self.last).square().mean(1)
        angle=error(self.target(),q[:,19:]).norm(dim=1)
        self.hold=t.where(valid&(angle<=GOAL),self.hold+1,0)
        success=(self.hold>=3)&(self.task=="reorient")
        self.goal_id+=success.long()
        self.hold=t.where(success,0,self.hold)
        r=.06+.07*near-.025*effort-.01*a.square().mean(1)-2*outside
        if self.task=="spin":
            r+=2.8*yaw.clamp(-.4,.4)-.36*off
        elif self.task=="reorient":
            r+=4.*(before-angle).clamp(-.6,.6)+.25*t.exp(-2*angle)+5.*success
        else:
            r+=.15*near-.025*rot.norm(dim=1)
        r=t.where(valid,r,0.)-7.*lost.float()
        timeout=self.age>=HORIZON
        self.last.copy_(a)
        return (r,lost,timeout,success,yaw,off,effort,near,limited),angle,outside


class Agent:
    def __init__(self,device,seed):
        t.manual_seed(seed)
        def net(out):
            network=nn.Sequential(nn.Linear(OBS,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,out))
            for layer in network:
                if isinstance(layer,nn.Linear):
                    nn.init.orthogonal_(layer.weight,1.414)
                    nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(network[-1].weight,.01 if out==16 else 1.)
            return network.to(device)
        self.actor=net(16)
        self.critic=net(1)
        self.params=list(self.actor.parameters())+list(self.critic.parameters())
        self.opt=t.optim.Adam(self.params,lr=3.e-4,eps=1e-5,foreach=False)
        self.gen=t.Generator(device=device).manual_seed(70000000+seed)
        self.device=device
        self.updates=0

    @t.no_grad()
    def collect(self,scene):
        rows=[]
        for _ in range(ROLLOUT):
            obs=scene.observe()
            mask=scene.age>=SETTLE
            eps=t.randn((scene.n,16),generator=self.gen,device=self.device)
            raw=self.actor(obs)+STD*eps
            value=self.critic(obs).squeeze(1)
            fields,_,_=scene.advance(raw.tanh())
            next_value=self.critic(scene.observe()).squeeze(1)
            r,lost,timeout=fields[:3]
            done=lost|timeout
            rows.append((obs,raw,-.5*eps.square().sum(1),value,r,lost,done,next_value,mask,*fields[3:]))
            if done.any():
                scene.reset(done)
        return tuple(t.stack(x) for x in zip(*rows,strict=True))

    def update(self,batch):
        x,raw,logp,value,reward,lost,done,boot,live,goal,yaw,off,effort,near,limited=batch
        a=t.zeros_like(value)
        trace=t.zeros_like(value[0])
        for j in reversed(range(ROLLOUT)):
            trace=reward[j]+.99*boot[j]*(~lost[j])-value[j]+.99*.95*trace*(~done[j])
            a[j]=trace
        returns=(a+value).reshape(-1)
        advantage=((a-a[live].mean())/(a[live].std(unbiased=False)+1.e-8)).flatten()
        x,raw=x.flatten(0,1),raw.flatten(0,1)
        score,valid=logp.flatten(),live.flatten()
        check(bool(valid.any()&t.isfinite(returns).all()),"invalid rollout")
        stats=[]
        for _ in range(4):
            perm=t.randperm(len(x),device=self.device,generator=self.gen)
            for i in perm.chunk(4):
                current=self.actor(x[i])
                lp=-.5*((raw[i]-current)/STD).square().sum(1)
                ratio=(lp-score[i]).exp()
                w=advantage[i]
                policy=-t.minimum(w*ratio,w*ratio.clamp(.8,1.2))
                actor=(policy*valid[i]).sum()/valid[i].sum().clamp_min(1)
                value_loss=(self.critic(x[i]).squeeze(1)-returns[i]).square().mean()
                loss=actor+.5*value_loss
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                norm=nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                self.opt.step()
                stats.append(t.stack([actor.detach(),value_loss.detach(),norm.detach()]))
        self.updates+=1
        return dict(update=self.updates,reward=float(reward.mean()),drops=int(lost.sum()),goals=int(goal.sum()),
                    signed_turn=float((yaw*live).sum()),limited=int(limited.sum()),valid=int(live.sum()),
                    losses=t.stack(stats).mean(0).cpu().tolist())

    def snapshot(self):
        return dict(actor=self.actor.state_dict(),critic=self.critic.state_dict(),optimizer=self.opt.state_dict(),
                    rng=self.gen.get_state(),updates=self.updates,actor_hash=digest(self.actor.state_dict()))
