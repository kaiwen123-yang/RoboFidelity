"""Closed-loop 32-action CPU branches. Only time zero shares the complete physical state."""
import argparse
import time
import copy
import sys
import json
from pathlib import Path
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_world_state as st
from tools import rf_world_rank as rank
from tools.rf_world_ppo import (N,STARTS,PERMS,AXES,TEST,load,save,check,digest,read,block,mask,
                                key,random_mask,variant,Replay,distance)

RULES=("rnd0","force","event","speed","td","energy","signed","shuffled")
WINDOWS={0:(64,224),1:(160,288,352)}


class Plant:
    def __init__(self):
        m,initial=st.fx.fresh()
        self.models={k:copy.copy(m) for k in st.PHYSICS}
        for k,(num,tol) in st.PHYSICS.items():
            self.models[k].opt.timestep=.002/num
            self.models[k].opt.tolerance=tol
        self.q0=t.tensor(initial[:19])
        self.v0=t.tensor(initial[19:])
        self.scale=t.tensor([.18,.32,.4]*4)
        self.jl,self.jh=t.tensor(m.jnt_range[m.actuator_trnid[:,0]].T,dtype=t.float32)
        self.lo,self.hi=t.tensor(m.actuator_ctrlrange.T,dtype=t.float32)
        self.trunk=m.body("trunk").id
        self.feet={m.geom(k).id:i for i,k in enumerate(("FL","FR","RL","RR"))}
        self.ds=[st.mj.MjData(m) for _ in range(N)]
        self.scratch=st.mj.MjData(m)
        self.geom=st.mj.MjData(m)
        self.spec=int(st.mj.mjtState.mjSTATE_INTEGRATION)

    def physics(self,axis,fine):
        q,v,xy,f=t.empty(N,19),t.empty(N,18),t.empty(10,N,2),t.empty(10,N,4)
        for k,ix in [(axis,t.where(~fine)[0]),("H",t.where(fine)[0])]:
            if not len(ix):continue
            ds=[self.ds[j] for j in ix.tolist()]
            y=st.solve(self.models[k],st.PHYSICS[k][0],ds,self.scratch,self.feet,
                       self.spec,np.empty((len(ds),self.width)),False)
            q[ix]=y[0];v[ix]=y[1];xy[:,ix]=y[2];f[:,ix]=y[3]
        return q,v,xy,f

    @t.no_grad()
    def rollout(self,root,z,states,nets,model,seed,u,p,start,axis,rule):
        actor,critic,_,ls,_=nets
        m=self.models["H"]
        self.width=states.shape[1]
        buf=np.empty(self.width)
        for i,d in enumerate(self.ds):
            st.mj.mj_resetData(m,d)
            st.mj.mj_setState(m,d,states[i],self.spec)
            st.mj.mj_getState(m,d,buf,self.spec)
            check(np.array_equal(states[i],buf),"initial state")
        q,v,prev,phase,gyro,heading,ref,last,plan,clock,serial=[z[k][0].clone() for k in
            ("q","v","prev","phase","gyro","heading","ref","last","plan","clock","serial")]
        hist=st.fx.Evidence(N,"cpu");shape=st.fx.Rewards(N,"cpu")
        hist.hist.copy_(z["hist"][0].transpose(0,1));hist.last.copy_(z["sg"][0]);shape.held.copy_(z["held"][0])
        history={};rows=[];chosen=[]
        draws=random_mask(seed,u,p,start,0)
        rng=t.Generator().manual_seed(seed*1000000+1000*u+500*p+start)
        for j in range(32):
            cmd=st.fx.command(plan,clock)
            nx=st.fx.command(plan,clock+1)
            obs=st.fx.observation(q[:,7:]-self.q0[7:],v[:,6:],.5*(v[:,3:6]+prev),
                                  gyro,last,cmd,phase,"track")
            mu=actor(obs)
            raw=mu+z["noise"][j]*ls.exp()
            act=raw.tanh()
            control=self.q0[7:]+self.scale*act
            control[:,::3]+=plan[:,6,None]
            control=control.clamp(self.lo,self.hi)
            if j==0 or rule=="H":
                check(t.equal(obs,z["obs"][j]) and t.equal(raw,z["raw"][j]) and
                      t.equal(control,z["ctrl"][j]),"action replay")
            for i,d in enumerate(self.ds):
                d.ctrl[:]=control[i].numpy()
                d.xfrc_applied[self.trunk,2]=-float(plan[i,5])
            stopped=cmd[:,0]==0
            if rule in st.PHYSICS:
                flags=t.full((N,),rule=="H",dtype=t.bool)
            elif rule=="rnd0":
                flags=draws[j]
            elif rule in ("force","speed","event"):
                from robofidelity.six import event_inputs
                sw,lk,_=event_inputs(hist.hist.amin(0),hist.hist[-1],hist.last,stopped,shape.held)
                score={"force":hist.hist[-1].amax(-1),"speed":v[:,:2].norm(dim=-1),
                       "event":2*sw.float()+lk.float()}[rule]
                flags=mask(score.expand(32,-1))[0]
            else:
                kin=[]
                for d in self.ds:
                    self.geom.qpos[:]=d.qpos;self.geom.qvel[:]=d.qvel
                    kin.append(st.fx.predict_inputs(m,self.geom,self.feet))
                current=dict(hist=hist.hist.transpose(0,1),sg=hist.last,held=shape.held,cmd=cmd,
                            v=v,q=q,kin=t.tensor(np.array(kin)),obs=obs,raw=raw,mu=mu,serial=serial,last=last)
                for name,x in current.items():
                    if j==0:history[name]=t.zeros((32,*x.shape),dtype=x.dtype)
                    history[name][j]=x
                # Future rows are zero padding. All transforms are pointwise or prefix-only.
                scores=rank.predict(history,nets,model,axis)
                flags=mask(scores["signed" if rule=="shuffled" else rule])[j]
                if rule=="shuffled":flags=flags[t.randperm(N,generator=rng)]
            if rule in RULES: check(int(flags.sum())==4,"closed-loop budget")
            chosen.append(flags)
            prev=v[:,3:6].clone()
            q,v,xy,force=self.physics(axis,flags)
            heading=heading+.02*cmd[:,1]
            ref=ref+.02*t.stack([cmd[:,0]*heading.cos(),cmd[:,0]*heading.sin()],1)
            phase=phase+st.fx.PHASE
            row,hist,shape,gyro=st.effect(q,v,xy,force,obs,prev,act,last,phase,gyro,heading,ref,
                self.q0,self.jl,self.jh,cmd,nx,hist.hist,hist.last,shape.held,critic)
            if rule=="H":
                check(all(t.equal(row[k],z["H_"+k][j]) for k in ("q","v","force","parts","label","term")),
                      "closed-loop H mismatch")
            rows.append(dict(obs=obs,raw=raw,mu=mu,old=critic(obs).flatten(),parts=row["parts"],
                label=row["label"],term=row["term"],fall=row["fall"],bad=row["bad"],x=q[:,:2].clone(),
                speederr=(row["speed"]-cmd[:,0]).abs(),swap=row["swap"],hold=row["lock"]))
            done=row["term"]
            last=act.clone();clock+=1
            if done.any():
                for i in t.where(done)[0].tolist():
                    d=self.ds[i]
                    st.mj.mj_resetData(m,d)
                    d.qpos[:]=self.q0.numpy();d.qvel[:]=self.v0.numpy()
                q[done]=self.q0;v[done]=self.v0
                hist.reset(done);shape.reset(done)
                serial[done]+=1
                ids=t.arange(N)+N*p
                fresh=st.fx.draw(2*ids,serial,760000+seed)
                fresh[:,9]=t.tensor([1000.,0.,30.])[(ids+seed)%3]
                plan[done]=fresh[done]
                phase[done]=plan[done,7];clock[done]=0
                heading[done]=0.;gyro[done]=0.;ref[done]=self.q0[:2]
                last[done]=0.;prev[done]=self.v0[3:6]
        data={k:t.stack([r[k] for r in rows]) for k in rows[0]}
        check(all(t.isfinite(v).all() for v in data.values()),"finite")
        check(not sum(w.number for d in (*self.ds,self.scratch,self.geom) for w in d.warning),"MuJoCo warning")
        return data,t.stack(chosen)


def paths(root,seed,u,p):
    check(seed in TEST,"held out")
    st.bind()
    t0=time.monotonic()
    case=key(seed,u,p)
    a=read(root,seed,u,p)
    with np.load(root/"raw"/(case+".npz"),allow_pickle=False) as f: states=f["state"]
    nets=st.networks(root,seed,u)
    model=rank.validate_model(root)
    robot=Plant()
    results=[]
    for start in WINDOWS[p]:
        i=STARTS.index(start)
        z=block(a,i)
        def run(axis,rule):
            d,choices=robot.rollout(root,z,states[i*32],nets,model,seed,u,p,start,axis,rule)
            replay=Replay(nets,d,block(a,(i+1)%len(STARTS)),u,start,PERMS[0])
            update=replay.update((d["parts"],d["label"],d["term"]))
            return d,choices,update
        h=run("H","H")
        for axis,ref in AXES.items():
            target=run(ref,ref)
            probes=rank.predict(z,nets,model,axis)
            arms={"high":h,"low":run(axis,axis)}
            for k in RULES:
                arms[k]=run(axis,k)
                if k in probes:
                    check(t.equal(mask(probes[k])[0],arms[k][1][0]),"first decision")
            scores={}
            for k,(d,selected,update) in arms.items():
                pos=(d["x"]-target[0]["x"]).norm(dim=-1)
                scores[k]=dict(strict=distance(update,target[2]),original=distance(update,h[2]),
                    fine=int(selected.sum()),mask=np.packbits(selected.numpy()).tobytes().hex(),
                    speed_mae=float(d["speederr"].mean()),falls=int(d["fall"].sum()),
                    limits=int(d["bad"].sum()),exchange=int(d["swap"].sum()),held=int(d["hold"].sum()),
                    mean_xy_drift_m=[float(pos[j].mean()) for j in (0,7,31)])
            results.append(dict(start=start,axis=axis,scores=scores,
                 reference_falls=int(target[0]["fall"].sum()),reference_limits=int(target[0]["bad"].sum())))
            print(case,start,axis,round(time.monotonic()-t0,2),flush=True)
    save(root/"paths"/(case+".json"),dict(schema="rf.world.closed.v1",seed=seed,update=u,panel=p,
         model=digest(root/"models/signed.json"),source=digest(__file__),input=digest(root/"receipts"/(case+".json")),
         results=results,seconds=time.monotonic()-t0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int)
    cli.add_argument("update",type=int)
    cli.add_argument("panel",type=int)
    a=cli.parse_args()
    paths(a.root,a.seed,a.update,a.panel)
