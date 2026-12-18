"""Separate diagnostic on the two historical 8015 policies. No fitting or PPO claims."""
import argparse
from collections import deque
import copy
import hashlib
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_world_state as st
from tools.rf_world_paths import Plant
from tools.rf_world_state import check,digest,load,save,PHYSICS,N

HORIZON=384


def terminal(q,m):
    up=1.-2*(q[:,4]**2+q[:,5]**2)
    f=(q[:,2]<.12)|(up<.36)
    b=((q[:,7:]<m.jl)|(q[:,7:]>m.jh)).any(1)
    return f.long()+2*b.long(),up


@t.no_grad()
def run(root,identity,p):
    st.bind()
    started=time.monotonic()
    robot=Plant()
    file=root.parent/"inputs/actors"/f"{identity}-8015.pt"
    models=load(ROOT/"data/rf_curve15/inputs.json")["models"]
    expected=next(x["checkpoint"] for x in models if x["name"]==identity+"-512")
    check(digest(file)==expected,"wrong 8015")
    weights=t.load(file,map_location="cpu",weights_only=True)
    check(weights["seed"]==8015 and weights["update"]==512,"model")
    actor,critic,_,_=st.fx.nets()
    actor.load_state_dict(weights["actor"]);critic.load_state_dict(weights["critic"])
    m=robot.models["H"]
    ds=robot.ds
    q=robot.q0.repeat(N,1);v=robot.v0.repeat(N,1)
    for i,d in enumerate(ds):
        d.qpos[:]=q[i].numpy();d.qvel[:]=v[i].numpy()
    ids=t.arange(N)+p*N
    plan=st.fx.draw(2*ids,t.zeros_like(ids),9218015)
    plan[:,9]=t.tensor([1000.,0.,30.])[ids%3]
    phase=plan[:,7].clone()
    prev=v[:,3:6].clone()
    gyro=t.zeros(N);last=t.zeros(N,12)
    size=st.mj.mj_stateSize(m,robot.spec)
    saved=[deque(maxlen=32) for _ in range(N)]
    first=[None]*N
    before=np.empty((N,size));after=before.copy()
    for tick in range(HORIZON):
        cmd=st.fx.command(plan,t.full((N,),tick))
        nx=st.fx.command(plan,t.full((N,),tick+1))
        x=st.fx.observation(q[:,7:]-robot.q0[7:],v[:,6:],.5*(v[:,3:6]+prev),gyro,last,cmd,phase,"track")
        action=actor(x).tanh()
        ctrl=robot.q0[7:]+robot.scale*action
        ctrl[:,::3]+=plan[:,6,None]
        ctrl=ctrl.clamp(robot.lo,robot.hi)
        prev=v[:,3:6].clone()
        phase=phase+st.fx.PHASE
        for j,d in enumerate(ds):
            if first[j] is not None:continue
            d.ctrl[:]=ctrl[j].numpy()
            d.xfrc_applied[robot.trunk,2]=-float(plan[j,5])
            st.mj.mj_getState(m,d,before[j],robot.spec)
            st.mj.mj_step(m,d,nstep=100)
            st.mj.mj_getState(m,d,after[j],robot.spec)
            q[j]=t.tensor(d.qpos);v[j]=t.tensor(d.qvel)
            saved[j].append((tick,before[j].copy(),after[j].copy(),prev[j].clone(),gyro[j].clone(),
                             action[j].clone(),nx[j].clone(),phase[j].clone(),cmd[j,1].clone()))
        term,_=terminal(q,robot)
        for j in range(N):
            if first[j] is None and int(term[j]):first[j]=[tick,int(term[j])]
        gyro=gyro+.02*(v[:,5]-cmd[:,1]);last=action
        if all(x is not None for x in first):break
    samples=[(j,*v) for j in range(N) for v in saved[j]]
    results=[]
    for i in range(0,len(samples),N):
        batch=samples[i:i+N]
        js,ticks,state,post,*signals=zip(*batch)
        previous,gy,act,nextcmd,ph,om=[t.stack(items) for items in signals]
        data={}
        for k,(sub,_) in PHYSICS.items():
            model=robot.models[k]
            states=np.stack(state)
            q,v,xy,f,native,end=st.solve(model,sub,ds[:len(js)],robot.scratch,
                                          robot.feet,robot.spec,states,True)
            if k=="H":check(np.array_equal(end,np.stack(post)),"boundary restoration")
            term,up=terminal(q,robot)
            obs=st.fx.observation(q[:,7:]-robot.q0[7:],v[:,6:],.5*(v[:,3:6]+previous),
                                  gy+.02*(v[:,5]-om),act,nextcmd,ph,"track")
            boot=critic(obs).flatten()
            check(t.isfinite(obs).all() and t.isfinite(boot).all(),"nonfinite")
            data[k]=[dict(term=int(term[j]),up=float(up[j]),z=float(q[j,2]),boot=float(boot[j]))
                     for j in range(len(js))]
        for j,idx in enumerate(js):
            row={k:v[j] for k,v in data.items()}
            check(row["H"]["term"]==(first[idx][1] if first[idx] and first[idx][0]==ticks[j] else 0),
                  "terminal replay")
            results.append(dict(world=int(ids[idx]),tick=ticks[j],parent=hashlib.sha256(state[j]).hexdigest(),arms=row))
    check(not sum(w.number for d in [*ds,robot.scratch] for w in d.warning),"physics warning")
    out=dict(schema="rf.world.limit.v1",identity=identity,panel=p,checkpoint=expected,source=digest(__file__),
             horizon=HORIZON,seed=8015,first=first,rows=results,elapsed_s=time.monotonic()-started)
    save(root/"boundary"/f"{identity}-{p}.json",out)
    print(identity,p,len(results),sum(x is not None for x in first),out["elapsed_s"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("identity",choices=("stock","fixed"))
    cli.add_argument("panel",type=int,choices=(0,1))
    a=cli.parse_args()
    run(a.root,a.identity,a.panel)
