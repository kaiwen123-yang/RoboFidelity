"""Continuous 32-update matched interventions in 16 Go2 environments. No GPU use."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st,rf_world_ppo as pr,rf_quality_rules as rules
from tools import rf_quality_behavior as behavior
from tools.rf_world_paths import Plant
from tools.rf_world_state import key,check,load,digest,save,TEST,STARTS,N

BUDGET=32
UPDATES=(128,448)
PANEL=2
START=224
ARMS=(*rules.METHODS,"low")
FAST=("random","matched","high","low","event")


def name(s,u,axis,method):
    return f"{s}-{u}-{axis}-{method}"


def cases():
    pairs=[(s,u) for u in UPDATES for s in TEST]
    return [(s,u,"H",m) for m in ("initial","high") for s,u in pairs]+[
        (s,u,axis,m) for m in ("reserve",*[k for k in ARMS if k!="reserve"])
        for axis in ("N","L") for s,u in pairs]


def fingerprint(nets):
    a=hashlib.sha256()
    for net in nets[:3]:
        for x in net.state_dict().values():a.update(x.detach().contiguous().numpy().tobytes())
    a.update(nets[3].detach().contiguous().numpy().tobytes())
    return a.hexdigest()


class Branch:
    def __init__(self,root,s,u,axis,method):
        self.root,self.s,self.u,self.axis,self.method=root,s,u,axis,method
        base=root.parent/"gain18"
        self.nets=st.networks(base,s,u)
        self.robot=plant=Plant()
        self.model=plant.models["H"]
        case=key(s,u,PANEL)
        self.source=digest(base/"receipts"/(case+".json"))
        check(self.source==load(base/"collect.json")["records"][case],"receipt")
        i=STARTS.index(START)
        self.first=z=pr.block(pr.read(base,s,u,PANEL),i)
        with np.load(base/"raw"/(case+".npz"),allow_pickle=False) as f:
            states=f["state"][i*32]
        self.initial=hashlib.sha256(states.tobytes()).hexdigest()
        tmp=np.empty(states.shape[1]);plant.width=states.shape[1]
        for j,d in enumerate(plant.ds):
            st.mj.mj_setState(self.model,d,states[j],plant.spec)
            st.mj.mj_getState(self.model,d,tmp,plant.spec)
            check(np.array_equal(tmp,states[j]),"parent state")
        for k in ("q","v","prev","phase","gyro","heading","ref","last","plan","clock","serial"):
            setattr(self,k,z[k][0].clone())
        self.hist=st.fx.Evidence(N,"cpu")
        self.shape=st.fx.Rewards(N,"cpu")
        self.hist.hist.copy_(z["hist"][0].transpose(0,1))
        self.hist.last.copy_(z["sg"][0]);self.shape.held.copy_(z["held"][0])
        self.ids=t.arange(N)+N*PANEL
        self.params=rules.models(root,axis) if method not in FAST else None
        self.stream=t.Generator().manual_seed(13000000+s*1000+u)
        self.sampler=t.Generator().manual_seed(31310000+s*1000+u)
        self.tape=None
        if method=="matched":
            src=root/"train"/(name(s,u,axis,"reserve")+".json")
            rec=load(src)
            check(rec["initial"]==self.initial and rec["status"]=="finished","quantity control")
            self.tape=[d["counts"] for d in rec["training"]]
            self.paired=digest(src)

    def reset(self,done):
        plant=self.robot
        for i in t.where(done)[0].tolist():
            d=plant.ds[i]
            st.mj.mj_resetData(self.model,d)
            d.qpos[:]=plant.q0.numpy();d.qvel[:]=plant.v0.numpy()
        self.q[done]=plant.q0;self.v[done]=plant.v0
        self.hist.reset(done);self.shape.reset(done)
        self.serial[done]+=1
        fresh=st.fx.draw(2*self.ids,self.serial,760000+self.s)
        fresh[:,9]=t.tensor([1000.,0.,30.])[(self.ids+self.s)%3]
        self.plan[done]=fresh[done];self.phase[done]=self.plan[done,7];self.clock[done]=0
        self.heading[done]=0.;self.gyro[done]=0.;self.ref[done]=plant.q0[:2]
        self.last[done]=0.;self.prev[done]=plant.v0[3:6]

    def choose(self,j,cmd,obs,mu,raw,rnd,bank,history,it):
        if self.method=="high":return t.ones(N,dtype=t.bool)
        if self.method=="low":return t.zeros(N,dtype=t.bool)
        if self.method=="random":return rules.top(rnd,4)
        if self.method=="matched":return rules.top(rnd,self.tape[it][j])
        if self.method=="event":
            from robofidelity.six import event_inputs
            sw,lock,_=event_inputs(self.hist.hist.amin(0),self.hist.hist[-1],self.hist.last,cmd[:,0]==0,self.shape.held)
            return rules.top(2*sw.float()+lock.float(),4)
        kin=[]
        plant=self.robot
        for d in plant.ds:
            plant.geom.qpos[:]=d.qpos;plant.geom.qvel[:]=d.qvel
            kin.append(st.fx.predict_inputs(self.model,plant.geom,plant.feet))
        current=dict(hist=self.hist.hist.transpose(0,1),sg=self.hist.last,held=self.shape.held,cmd=cmd,
            v=self.v,q=self.q,kin=t.tensor(np.array(kin)),obs=obs,raw=raw,mu=mu,serial=self.serial,last=self.last)
        for k,x in current.items():
            if j==0:history[k]=t.zeros((32,*x.shape),dtype=x.dtype)
            history[k][j]=x
        features,_,_,old=rules.base.inputs(history,self.nets,self.params[2],self.axis)
        scores=rules.decisions(features,old,self.params)
        return rules.choose_one(self.method,scores,j,bank,self.params[0]["cut"],rnd)

    @t.no_grad()
    def rollout(self,it):
        actor,critic,aux,ls,_=self.nets
        plant=self.robot
        noise=self.first["noise"] if it==0 else t.randn((32,N,12),generator=self.stream)
        rand=t.rand((32,N),generator=self.sampler)
        history={};bank=rules.Bank();rows=[];selected=[];seconds=0.
        for j in range(32):
            cmd=st.fx.command(self.plan,self.clock)
            nx=st.fx.command(self.plan,self.clock+1)
            obs=st.fx.observation(self.q[:,7:]-plant.q0[7:],self.v[:,6:],.5*(self.v[:,3:6]+self.prev),
                                  self.gyro,self.last,cmd,self.phase,"track")
            mu=actor(obs);raw=mu+noise[j]*ls.exp();act=raw.tanh()
            if it==0 and (j==0 or self.method=="high"):
                check(t.equal(obs,self.first["obs"][j]) and t.equal(raw,self.first["raw"][j]),"initial action")
            ctrl=plant.q0[7:]+plant.scale*act
            ctrl[:,::3]+=self.plan[:,6,None]
            ctrl=ctrl.clamp(plant.lo,plant.hi)
            for i,d in enumerate(plant.ds):
                d.ctrl[:]=ctrl[i].numpy()
                d.xfrc_applied[plant.trunk,2]=-float(self.plan[i,5])
            stamp=time.monotonic()
            flags=self.choose(j,cmd,obs,mu,raw,rand[j],bank,history,it)
            seconds+=time.monotonic()-stamp
            selected.append(flags)
            self.prev=self.v[:,3:6].clone()
            self.q,self.v,xy,force=plant.physics(self.axis,flags)
            self.heading=self.heading+.02*cmd[:,1]
            self.ref=self.ref+.02*t.stack([cmd[:,0]*self.heading.cos(),cmd[:,0]*self.heading.sin()],1)
            self.phase=self.phase+st.fx.PHASE
            r,self.hist,self.shape,self.gyro=st.effect(self.q,self.v,xy,force,obs,self.prev,act,self.last,
                self.phase,self.gyro,self.heading,self.ref,plant.q0,plant.jl,plant.jh,cmd,nx,
                self.hist.hist,self.hist.last,self.shape.held,critic)
            if it==0 and self.method=="high":
                check(all(t.equal(r[k],self.first["H_"+k][j]) for k in ("q","v","parts","label","term")),
                      "baseline first rollout")
            self.clock+=1;self.last=act
            timeout=self.clock>=600
            done=r["term"]|timeout
            rows.append(dict(obs=obs,mu=mu,raw=raw,old=critic(obs).flatten(),parts=r["parts"],label=r["label"],
                 done=done,timeout=timeout,fall=r["fall"],limit=r["bad"],speed=(r["speed"]-cmd[:,0]).abs()))
            if bool(done.any()):self.reset(done)
        z={k:t.stack([r[k] for r in rows]) for k in rows[0]}
        m=t.stack(selected)
        count=m.sum(1)
        check(int(m.sum())=={"high":512,"low":0}.get(self.method,128),"quota")
        if self.method in rules.FIXED:check(bool((count==4).all()),"fixed quota")
        check(all(t.isfinite(x).all() for x in z.values()),"nonfinite")
        return z,dict(iteration=it+1,counts=count.tolist(),mask=np.packbits(m.numpy()).tobytes().hex(),
            forced=bank.forced,selector_s=seconds,noise=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
            limits=int(z["limit"].sum()),timeout=int(z["timeout"].sum()),falls=int(z["fall"].sum()),
            tracking=float(z["speed"].mean()),substeps=51200 if self.axis!="L" else 25600+50*int(m.sum()))


def branch(root,s,u,axis,method,trial=False):
    st.bind()
    check((s,u,axis,method) in cases(),"unplanned branch")
    tic=time.monotonic()
    label=name(s,u,axis,method)
    env=Branch(root,s,u,axis,method)
    base=root/("checks" if trial else "train")
    metrics=[];evaluations={};initial_weights=fingerprint(env.nets)
    if method=="initial":
        evaluations["0"]=behavior.evaluate(env.nets[0],env.robot)
    else:
        for it in range(2 if trial else BUDGET):
            z,stats=env.rollout(it)
            replay=pr.Replay(env.nets,z,env.first,u+it,0,718217+it)
            delta=replay.update((z["parts"],z["label"],z["done"]))
            env.nets=(replay.actor,replay.critic,replay.aux,replay.ls.detach().clone(),replay.optimizer.state_dict())
            stats.update(delta=float(delta[0].norm()),weights=fingerprint(env.nets),
                         permutation=hashlib.sha256(replay.ids.numpy().tobytes()).hexdigest())
            metrics.append(stats)
            if it+1 in (16,32) or (trial and it==1):
                evaluations[str(it+1)]=behavior.evaluate(replay.actor,env.robot,subset=it+1!=32)
            if it==0 or (it+1)%4==0:print(label,it+1,stats["falls"],round(time.monotonic()-tic,1),flush=True)
    check(not sum(w.number for d in (*env.robot.ds,env.robot.scratch,env.robot.geom) for w in d.warning),
          "simulation warning")
    if not trial and method!="initial":
        network,critic,aux,ls,opt=env.nets
        path=base/(label+".pt")
        with path.open("xb") as f:
            t.save(dict(actor=network.state_dict(),critic=critic.state_dict(),aux=aux.state_dict(),
                        logstd=ls,optimizer=opt,branch=label,updates=BUDGET,seed=s,parent=u),f)
        checkpoint=digest(path)
    else:checkpoint=None
    result=dict(source=digest(__file__),evaluation=digest(behavior.__file__),rules=digest(rules.__file__),
        design=digest(root/"design.json"),model=digest(root/"models/quality.json"),seed=s,update=u,axis=axis,
        method=method,initial=env.initial,initial_weights=initial_weights,origin=env.source,training=metrics,
        reference=getattr(env,"paired",None),panels=evaluations,seconds=time.monotonic()-tic,
        status="trial" if trial else "finished",checkpoint=checkpoint)
    save(base/(label+".json"),result)
    print(label,"done",round(result["seconds"],1),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int)
    parser.add_argument("update",type=int)
    parser.add_argument("axis")
    parser.add_argument("method")
    parser.add_argument("--trial",action="store_true")
    args=parser.parse_args()
    branch(args.root,args.seed,args.update,args.axis,args.method,args.trial)
