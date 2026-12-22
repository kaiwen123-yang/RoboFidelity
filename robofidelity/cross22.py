"""Headless, simulation-only cross-robot PPO development tasks. No Go2 qualification inherited."""
from pathlib import Path
import hashlib
import json
import math
import time
import numpy as np
import mujoco as mj
import torch as t
from torch import nn

BASE=Path(__file__).resolve().parents[1]/"data/cross22/models"
SOURCES={"g1":"unitree_g1/scene_mjx.xml","panda":"franka_emika_panda/mjx_single_cube.xml"}
SIZES={"g1":(36,35,29),"panda":(16,15,8)}
HORIZON={"g1":125,"panda":80}
ROLL=32


def check(value,why):
    if not value:raise ValueError(why)


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def digest(*parts):
    h=hashlib.sha256()
    def visit(z):
        if isinstance(z,dict):
            for k in sorted(z,key=str):visit(k);visit(z[k])
        elif isinstance(z,(list,tuple)):
            for v in z:visit(v)
        elif isinstance(z,t.Tensor):
            y=z.detach().cpu().contiguous()
            h.update(str((y.dtype,list(y.shape))).encode());h.update(y.numpy().tobytes())
        else:h.update(repr(z).encode()+b"|")
    visit(parts)
    return h.hexdigest()


def model(robot,ms):
    check(ms in (1,2),"step")
    for k,v in json.loads((BASE/"manifest.json").read_bytes())["files"].items():
        check(sha(BASE/k)==v["local"],"fixture "+k)
    m=mj.MjModel.from_xml_path(str(BASE/SOURCES[robot]))
    check((m.nq,m.nv,m.nu)==SIZES[robot] and m.nmesh==0,"model")
    m.opt.timestep=ms*.001
    m.opt.iterations=50
    m.opt.ls_iterations=30
    m.opt.tolerance=1e-8
    m.opt.jacobian=mj.mjtJacobian.mjJAC_DENSE
    m.opt.solver=mj.mjtSolver.mjSOL_NEWTON
    return m


def keyframe(robot):return "home" if robot=="g1" else "pickup"


class Native:
    """One CPU data array per world. Observations and rewards use the same code as GPU trials."""
    def __init__(self,robot,n,ms):
        self.robot,self.ms,self.n=robot,ms,n
        self.m=m=model(robot,ms)
        self.d=[mj.MjData(m)for _ in range(n)]
        self.q=t.zeros(n,m.nq);self.v=t.zeros(n,m.nv)
        self.sub=20//ms
        self.refills=0

    def reset(self,mask,q,v):
        for i in np.flatnonzero(mask.numpy()):
            d=self.d[i]
            mj.mj_resetData(self.m,d)
            d.qpos[:]=q[i].numpy()
            d.qvel[:]=v[i].numpy()
        self.q[mask]=q[mask];self.v[mask]=v[mask]

    def step(self,u,force):
        ctrl=u.numpy();w=force.numpy()
        for i,d in enumerate(self.d):
            d.ctrl[:]=ctrl[i]
            if self.robot=="g1":d.xfrc_applied[1,:2]=w[i]
            mj.mj_step(self.m,d,nstep=self.sub)
            if any(v.number for v in d.warning):raise ValueError(f"simulation warning in world {i}")
        self.q.copy_(t.from_numpy(np.stack([d.qpos for d in self.d])))
        self.v.copy_(t.from_numpy(np.stack([d.qvel for d in self.d])))


class Task:
    """Private disturbance and scenario state. A fresh seed never inherits another learner's history."""
    def __init__(self,plant,slice_,seed,device):
        m=plant.m
        self.m,self.plant,self.sl,self.device=m,plant,slice_,device
        self.seed,self.robot=seed,plant.robot
        self.n=slice_.stop-slice_.start
        self.horizon=HORIZON[self.robot]
        key=m.key(keyframe(self.robot))
        make=lambda v:t.tensor(v,dtype=t.float32,device=device)
        self.home=make(key.qpos)
        self.u0=make(key.ctrl)
        self.lo,self.hi=make(m.actuator_ctrlrange.T)
        self.scale=make([.18]*12+[.12]*17 if self.robot=="g1" else [.057,.057,.057,.057,.055,.055,.055,.010])
        self.episode=t.full((self.n,),-1,device=device,dtype=t.int64)
        self.age=t.zeros_like(self.episode)
        self.index=t.arange(self.n,device=device)
        self.prev=t.zeros(self.n,m.nu,device=device)
        self.kick=t.zeros(self.n,2,device=device)
        self.dimension=m.nq+m.nv+m.nu+3

    def starts(self,mask):
        self.episode[mask]+=1
        self.age[mask]=0
        self.prev[mask]=0
        # Counter-based draws keyed only by task, private episode and local world.
        w=(self.index+1)*8191+self.seed*107+(self.episode+1)*65537
        r=(w[:,None]*997+t.arange(6,device=self.device)*8191)&0xffffffff
        for _ in range(2):r=((r^(r>>16))*0x45d9f3b)&0xffffffff
        x=((r^(r>>16))&0xffffff).float()/(1<<23)-1
        q=self.home.repeat(self.n,1)
        v=t.zeros(self.n,self.m.nv,device=self.device)
        if self.robot=="g1":
            q[:,2]+=.003
            v[:,:2]=.06*x[:,:2]
            v[:,3:5]=.08*x[:,2:4]
            self.kick[mask]=x[mask,4:]*65
        else:
            q[:,9:11]+=x[:,:2]*.012
        return q,v

    def observe(self):
        q=self.plant.q[self.sl];v=self.plant.v[self.sl]
        clock=self.age.float()/self.horizon
        return t.cat([(q-self.home)*4,(v*.25).clamp(-5,5),self.prev,clock[:,None],self.kick/65],1)

    def control(self,a):
        self.prev.copy_(a)
        ctrl=self.u0+a*self.scale
        if self.robot=="panda":
            # Residual grasp from the supplied pickup pose, not a reach-from-home task.
            lift=.17*((self.age.float()-16)/30).clamp(0,1)
            ctrl[:,1]-=lift
            ctrl[:,5]-=lift
            ctrl[:,7]=.003+.010*a[:,7]
        return ctrl.clamp(self.lo,self.hi),self.kick*((self.age>=22)&(self.age<27))[:,None]

    def feedback(self):
        self.age+=1
        q=self.plant.q[self.sl];v=self.plant.v[self.sl]
        effort=self.prev.square().mean(1)
        if self.robot=="g1":
            z=q[:,2]
            up=1-2*q[:,4:6].square().sum(1)
            drift=q[:,:2].square().sum(1)
            reward=.45*up+.25*t.exp(-12*drift)+.3*t.exp(-1.5*v[:,:2].square().sum(1))-.02*effort
            failed=(z<.55)|(up<.70)|(drift>.36)
            good=(z>.69)&(up>.94)&(drift<.04)&(v[:,:2].square().sum(1)<.25)
            metric=z
        else:
            z=q[:,11]
            drift=(q[:,9:11]-self.home[9:11]).square().sum(1)
            fingers=q[:,7:9]
            closed=(fingers.sum(1)-.04).abs()
            reward=.60*((z-.03)/.10).clamp(0,1)+.22*t.exp(-70*closed)+.18*t.exp(-140*drift)-.02*effort
            failed=(z<-.01)|(drift>.09)
            good=(z>.10)&(drift<.01)&(closed<.009)
            metric=z
        return reward-2.*failed,failed,(self.age>=self.horizon),good,metric


def network(obs,act,device,seed):
    t.manual_seed(seed)
    def net(size):
        return nn.Sequential(nn.Linear(obs,64),nn.Tanh(),nn.Linear(64,64),nn.Tanh(),nn.Linear(64,size)).to(device)
    a=net(act);c=net(1)
    with t.no_grad():a[-1].weight.mul_(.02);a[-1].bias.zero_()
    return a,c


class Learner:
    def __init__(self,task):
        self.task=task
        self.actor,self.critic=network(task.dimension,task.m.nu,task.device,task.seed)
        self.params=[*self.actor.parameters(),*self.critic.parameters()]
        self.opt=t.optim.Adam(self.params,lr=3e-4,eps=1e-5,foreach=False)
        self.random=t.Generator(device=task.device).manual_seed(2100000+task.seed)
        self.initial=digest(self.actor.state_dict(),self.critic.state_dict())
        self.update=0
        self.window=[]

    @t.no_grad()
    def sample(self):
        x=self.task.observe()
        mean=self.actor(x)
        eps=t.randn(mean.shape,device=x.device,generator=self.random)
        raw=mean+.4*eps
        self.window.append([x,raw,-.5*eps.square().sum(1),self.critic(x).flatten()])
        return self.task.control(raw.tanh())

    def learn(self):
        check(len(self.window)==ROLL,"private time")
        x,a,logp,v,r,done,term,boot=map(t.stack,zip(*self.window))
        self.window.clear()
        g=t.zeros_like(r[0])
        advantage=t.empty_like(r)
        for i in reversed(range(ROLL)):
            g=r[i]+.99*boot[i]*(~term[i])-v[i]+.99*.95*g*(~done[i])
            advantage[i]=g
        target=advantage+v
        norm=(advantage-advantage.mean())/(advantage.std()+1e-8)
        x,a,logp,norm,target=[z.flatten(0,1)for z in (x,a,logp,norm,target)]
        for _ in range(3):
            perm=t.randperm(len(x),generator=self.random,device=x.device)
            for ids in perm.chunk(4):
                ratio=(-.5*((a[ids]-self.actor(x[ids]))/.4).square().sum(1)-logp[ids]).exp()
                loss=-t.minimum(ratio*norm[ids],ratio.clamp(.8,1.2)*norm[ids]).mean()
                loss+=.5*(self.critic(x[ids]).flatten()-target[ids]).square().mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=True)
                self.opt.step()
        self.update+=1
        return {"update":self.update,"reward":float(r.mean()),"unsafe":int(term.sum()),
                "completed":int(done.sum()),"loss":float(loss.detach())}

    def snapshot(self):
        x=self.task
        return dict(seed=x.seed,robot=x.robot,update=self.update,actor=self.actor.state_dict(),
                    critic=self.critic.state_dict(),adam=self.opt.state_dict(),rng=self.random.get_state(),
                    initial=self.initial)


class Cohort:
    def __init__(self,plant,width,n,device):
        self.plant,self.width,self.n,self.device=plant,width,n,device
        self.people=[None]*width
        check(plant.n==width*n,"cohort")
        self.zq=t.zeros_like(plant.q);self.zv=t.zeros_like(plant.v)
        self.control=t.zeros(plant.n,plant.m.nu,device=device)
        self.force=t.zeros(plant.n,2,device=device)
        self.reset=t.zeros(plant.n,dtype=t.bool,device=device)

    def admit(self,slot,seed):
        check(self.people[slot] is None,"occupied")
        sl=slice(slot*self.n,(slot+1)*self.n)
        task=Task(self.plant,sl,seed,self.device)
        learner=Learner(task)
        self.people[slot]=learner
        self.reset.zero_()
        self.reset[sl]=True
        self.zq[sl],self.zv[sl]=task.starts(self.reset[sl])
        self.plant.reset(self.reset,self.zq,self.zv)
        return learner

    def advance(self):
        active=[x for x in self.people if x is not None]
        check(active,"empty")
        with t.no_grad():
            for _ in range(ROLL):
                self.control.zero_();self.force.zero_();self.reset.zero_()
                for l in active:
                    sl=l.task.sl
                    self.control[sl],self.force[sl]=l.sample()
                self.plant.step(self.control,self.force)
                check(bool(t.isfinite(self.plant.q).all()&t.isfinite(self.plant.v).all()),"non-finite state")
                for l in active:
                    task=l.task
                    r,term,timeout,_,_=task.feedback()
                    done=term|timeout
                    l.window[-1].extend((r,done,term,l.critic(task.observe()).flatten()))
                    self.reset[task.sl]=done
                if self.reset.any():
                    for l in active:
                        sl=l.task.sl
                        self.zq[sl],self.zv[sl]=l.task.starts(self.reset[sl])
                    self.plant.reset(self.reset,self.zq,self.zv)
        return {l.task.seed:l.learn()for l in active}


@t.no_grad()
def evaluate(robot,actor,scenarios,n=16):
    """Independent native evaluation at 1 ms, same held-out commands across all algorithms."""
    env=Native(robot,n,1)
    task=Task(env,slice(0,n),scenarios,"cpu")
    mask=t.ones(n,dtype=t.bool)
    q,v=task.starts(mask)
    env.reset(mask,q,v)
    alive=mask.clone()
    held=t.zeros(n,dtype=t.long)
    contacts=t.zeros(n,dtype=t.long)
    minimum=1e6*t.ones(n)
    rewards=0.
    if robot=="panda":
        cube=env.m.geom("box").id
        pads={env.m.geom(k+"_finger_pad").id for k in ("left","right")}
    for i in range(task.horizon):
        u=t.zeros(n,task.m.nu) if actor is None else actor(task.observe()).tanh()
        ctrl,force=task.control(u)
        env.step(ctrl,force)
        r,fail,_,good,z=task.feedback()
        rewards+=float(r[alive].sum())
        alive&=~fail
        if robot=="panda":
            both=[]
            for d in env.d:
                touch={int(b if a==cube else a)for a,b in d.contact.geom if a==cube or b==cube}
                both.append(pads<=touch)
            both=t.tensor(both)
            contacts+=both.long()
            good&=both
        held=t.where(good&alive,held+1,0)
        if i>=task.horizon-10:minimum=t.minimum(minimum,z)
    return dict(success=int((held>=10).sum()),trials=n,unsafe=int((~alive).sum()),hold=held.tolist(),
                min_height=minimum.tolist(),two_pads=contacts.tolist() if robot=="panda" else None,
                cumulative_reward=rewards/n,step_ms=1,scenario=scenarios)
