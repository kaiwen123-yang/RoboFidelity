"""Small, deterministic 600-decision CPU panel. Never counted as an official GPU E12 evaluation."""
from __future__ import annotations
import hashlib
from pathlib import Path
import time
from unittest.mock import patch
import numpy as np
import torch as t
from tools import rf_world_state as st
from tools.rf_world_state import ROOT,check,digest


def matrix():
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    mats=[];ids=[]
    check(digest(ROOT/"data/restart_cross/evaluation-repair.json")==
        "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","command manifest")
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"):
        for k,(panel,offset) in enumerate((("now",3),("lag30",11),("straight",27))):
            d=schedule(panel)
            for j in range(6):
                for side in (0,1):
                    idx=j*64+32*side+offset
                    ids.append((panel,idx))
                    mats.append({key:(d[key][:,idx] if d[key].ndim==2 else d[key][idx])
                             for key in ("request","omega","cue","bias","down_N","phases","vy0","stop","restart")})
    out={k:np.stack([r[k] for r in mats],axis=-1) for k in mats[0]}
    check(len(ids)==36 and (out["stop"]>=0).sum()==30,"balanced subset")
    return ids,out


@t.no_grad()
def evaluate(actor,initial,subset=False):
    from p03.e11_signal import panel_metrics
    from p04.e12_score import exchanges
    stamp=time.monotonic()
    ids,x=matrix()
    if subset:
        chosen=[i for i in range(36) if i%2==(i//2)%2]
        ids=[ids[i] for i in chosen]
        x={k:v[...,chosen] for k,v in x.items()}
    n=len(ids)
    robot=initial
    m=robot.models["H"]
    ds=[st.mj.MjData(m) for _ in ids]
    q=robot.q0.repeat(n,1)
    v=robot.v0.repeat(n,1)
    v[:,1]+=t.tensor(x["vy0"],dtype=t.float32)
    for i,d in enumerate(ds):d.qpos[:]=q[i].numpy();d.qvel[:]=v[i].numpy()
    q0=q.clone()
    cmd=t.tensor(np.stack([x["request"],x["omega"],x["cue"]],-1),dtype=t.float32)
    phase=t.tensor(x["phases"],dtype=t.float32)
    prev=v[:,3:6].clone()
    gyro=t.zeros(n)
    last=t.zeros(n,12)
    xy=np.zeros((6000,n,2),dtype="f4")
    pos=np.zeros_like(xy)
    fz=np.zeros((6000,n,4),dtype="f4")
    first=np.full(n,600,int);why=np.zeros(n,int)
    bias=t.tensor(x["bias"],dtype=t.float32)
    for j in range(600):
        obs=st.fx.observation(q[:,7:]-robot.q0[7:],v[:,6:],.5*(v[:,3:6]+prev),gyro,last,cmd[j],phase,"track")
        act=actor(obs).tanh()
        prev=v[:,3:6].clone()
        ctrl=robot.q0[7:]+act*robot.scale
        ctrl[:,::3]+=bias[j,:,None]
        ctrl=ctrl.clamp(robot.lo,robot.hi)
        for i,d in enumerate(ds):
            if first[i]!=600:continue
            d.ctrl[:]=ctrl[i].numpy()
            d.xfrc_applied[robot.trunk,2]=-x["down_N"][j,i]
            # Only the first second after restart needs forces for the exchange rule.
            b=int(x["restart"][i])
            need=b>=0 and b<=j<b+50
            for h in range(10):
                st.mj.mj_step(m,d,nstep=10)
                xy[10*j+h,i]=d.qvel[:2]
                pos[10*j+h,i]=d.qpos[:2]
                if need:fz[10*j+h,i]=st.fx.force(m,d,robot.feet)
            q[i]=t.tensor(d.qpos);v[i]=t.tensor(d.qvel)
        up=1-2*(q[:,4].square()+q[:,5].square())
        fail=((q[:,2]<.12)|(up<.36)).long()+2*((q[:,7:]<robot.jl)|(q[:,7:]>robot.jh)).any(1).long()
        check(t.isfinite(q).all() and t.isfinite(v).all() and t.isfinite(act).all(),"invalid panel")
        hit=(first==600)&(fail.numpy()>0)
        why[hit]=fail.numpy()[hit];first[hit]=j
        last=act
        phase=phase+st.fx.PHASE
        gyro=gyro+.02*(v[:,5]-cmd[j,:,1])
        if (first<600).all():break
    check(not sum(w.number for d in ds for w in d.warning) and np.isfinite(fz).all(),"invalid dynamics")
    x.update(pose=pos[9::10],vel=xy[9::10],first=first,reason=why,warning=np.zeros((600,n),int))
    stopped=np.flatnonzero(x["stop"]>=0)
    full=first[stopped]==600
    _,metrics=panel_metrics(x,stopped,full,xy)
    heading=np.cumsum(.02*x["omega"],0)
    passes=[];flags=[]
    for a,i in enumerate(stopped):
        position=False;visits=-1
        if full[a]:
            hd=np.repeat(heading[:,i],10)
            diff=np.diff(pos[:,i].astype(float),axis=0,prepend=q0[i,:2].double().numpy()[None])
            along=(diff*np.stack([np.cos(hd),np.sin(hd)],1)).sum(1)
            l=int(x["stop"][i]);r=int(x["restart"][i])
            position=all(along[10*h:10*h+500].sum()>=.01*x["request"][h:h+50,i].sum() for h in (l-50,r))
            visits=int(exchanges(fz[10*r:10*r+500,i].astype(float))[0])
        details=[bool(full[a]),*[bool(metrics[k][a]) for k in ("before","dense_settled","speed","progress")],
                 bool(position),visits>0]
        flags.append(details)
        passes.append(all(details))
    return dict(ids=ids,stops=stopped.tolist(),first=first.tolist(),reason=why.tolist(),flags=flags,
                success=sum(passes),fall=int(((why&1)!=0).sum()),limit=int(((why&2)!=0).sum()),
                total=n,denominator=len(stopped),duration_s=time.monotonic()-stamp,
                trace=hashlib.sha256(pos.tobytes()+xy.tobytes()+fz.tobytes()).hexdigest())
