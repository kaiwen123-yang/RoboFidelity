"""Stage II. Independent Go2 CPU state forks from pinned high-policy checkpoints."""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_six_campaign import check,load
from robofidelity.six import SEEDS,digest

UPDATES=(64,256,384,512)
STARTS=(64,160,224,288,352)
N=16
# Substeps per feedback interval and Newton tolerance. 10 feedback intervals/action.
PHYSICS={"H":(10,1e-8),"L":(5,1e-8),"F":(20,1e-8),"Q":(40,1e-8),
         "N":(10,1e-6),"T":(10,1e-12)}
DEV=SEEDS[:4]
TEST=SEEDS[4:]


def key(seed,u,p):
    return f"{seed}-{u}-{p}"


def save(path,data):
    check(not path.exists(),str(path.name)+" exists")
    tmp=path.with_suffix(path.suffix+".pending")
    with tmp.open("x",encoding="utf8",newline="\n") as f:
        json.dump(data,f,allow_nan=False,sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def bind():
    global t,np,mj,fx
    check(__debug__ and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and
          os.environ.get("CODEX_HOOK")=="0","dedicated CPU process required")
    from studies.adaptive import collect as fx
    t,np,mj=fx.torch,fx.np,fx.mj
    t.set_num_threads(1)
    t.use_deterministic_algorithms(True)
    check(mj.__version__=="4.0.0","MuJoCo version")


def networks(root,seed,u):
    pin=load(root/"design.json")
    path=root.parent/"six"/"full/high"/str(seed)/f"update-{u:06d}.pt"
    ck=pin["checkpoints"][str(seed)][str(u)]
    check(digest(path)==ck["checkpoint"],"wrong checkpoint")
    data=t.load(path,map_location="cpu",weights_only=True)
    check(data["seed"]==seed and data["update"]==u and data["protocol"]["method"]=="high" and
          data["treatment"]=="coupled" and data["arm"]=="keep_avg","wrong policy")
    nets=fx.nets()
    for model,name in zip(nets[:3],("actor","critic","aux")):
        model.load_state_dict(data[name])
    opt=data["optimizer"]
    check(len(opt["state"])==17 and all(int(v["step"])==32*u for v in opt["state"].values()),"Adam state")
    h=hashlib.sha256()
    for k,w in sorted(data["actor"].items()):
        h.update(k.encode())
        h.update(w.contiguous().numpy().tobytes())
    check(h.hexdigest()==ck["actor"],"actor")
    return (*nets[:3],data["logstd"].detach(),opt)


def solve(m,sub,ds,scratch,feet,spec,state,restore):
    n=len(ds)
    xy=np.empty((10,n,2),np.float32)
    aligned=np.empty((10,n,4),np.float32)
    native=np.empty_like(aligned)
    post=np.empty_like(state)
    temp=np.empty(state.shape[1])
    for j,d in enumerate(ds):
        if restore:
            mj.mj_setState(m,d,state[j],spec)
            mj.mj_getState(m,d,temp,spec)
            check(np.array_equal(temp,state[j]),"incomplete parent copy")
        clock=d.time
        for tick in range(10):
            mj.mj_step(m,d,nstep=sub)
            xy[tick,j]=d.qvel[:2]
            native[tick,j]=fx.force(m,d,feet)
            mj.mj_getState(m,d,temp,spec)
            mj.mj_setState(m,scratch,temp,spec)
            mj.mj_forward(m,scratch)
            aligned[tick,j]=fx.force(m,scratch,feet)
        check(abs(d.time-clock-.02)<1e-9,"physics clock")
        post[j]=temp
    q=t.tensor(np.stack([d.qpos for d in ds]),dtype=t.float32)
    v=t.tensor(np.stack([d.qvel for d in ds]),dtype=t.float32)
    return q,v,t.from_numpy(xy),t.from_numpy(aligned),t.from_numpy(native),post


def effect(q,v,xy,force,obs,prev,ctrl_action,last,phase,gyro,heading,ref,q0,jl,jh,cmd,nx,hs,sg,held,critic):
    speed,omega,_=cmd.unbind(1)
    stopped=speed==0
    up=1.-2*(q[:,4].square()+q[:,5].square())
    fall=(q[:,2]<.12)|(up<.36)
    bad=((q[:,7:]<jl)|(q[:,7:]>jh)).any(1)
    term=fall|bad
    c,s=heading.cos(),heading.sin()
    forward=c*v[:,0]+s*v[:,1]
    err=(forward-speed).abs()
    lat=-s*v[:,0]+c*v[:,1]
    delta=q[:,:2]-ref
    cross=-s*delta[:,0]+c*delta[:,1]
    w,x,y,z=q[:,3:7].unbind(1)
    yaw=t.atan2(2*(w*z+x*y),1.-2*(y*y+z*z))
    track=(1.8*t.exp(-24*err.square())+.60*up+.52*t.exp(-6*(v[:,5]-omega).square())
           -.55*(1.-t.exp(-42*lat.square()))-.30*(1.-t.exp(-10*cross.square()))
           -.35*(1.-t.exp(-8*(yaw-heading).square()))-.25*lat.square()
           -.02*v[:,3:5].square().sum(1)-20*(q[:,2]-.29).square()
           -.008*(last-ctrl_action).square().sum(1)-.0003*v[:,6:].square().sum(1))
    history=fx.Evidence(len(q),"cpu")
    history.hist.copy_(hs)
    history.last.copy_(sg)
    shaping=fx.Rewards(len(q),"cpu")
    shaping.held.copy_(held)
    label,_,swap,_=history.read(force,~stopped)
    bonus,locked=shaping.compute(stopped,xy,swap,term)
    exchange=1.6*swap*(~stopped)*(~term)
    hold=bonus*stopped
    gyron=gyro+.02*(v[:,5]-omega)
    next_obs=fx.observation(q[:,7:]-q0[7:],v[:,6:],.5*(v[:,3:6]+prev),gyron,
                            ctrl_action,nx,phase,"track")
    boot=critic(next_obs).flatten()
    # Additive TD paths. A terminal action clears bootstrapping, not time-limit truncation.
    pieces=t.stack([track,exchange,hold,-5.*term.float(),.99*boot*(~term)],-1)
    data=dict(parts=pieces,label=label,term=term,fall=fall,bad=bad,lock=locked,swap=swap,
              speed=forward,q=q,v=v,force=force.transpose(0,1),boot=boot)
    return data,history,shaping,gyron


def collect(root,seed,u,p,trial):
    bind()
    name=key(seed,u,p)
    plan_spec=load(root/"design.json")
    for f,h in plan_spec["inputs"].items():
        check(digest(ROOT/f)==h,"changed input "+f)
    actor,critic,aux,ls,opt=networks(root,seed,u)
    model,initial=fx.fresh()
    check(model.opt.timestep==.0002 and model.opt.tolerance==1e-8,"Go2")
    m={k:copy.copy(model) for k in PHYSICS}
    for k,(sub,tol) in PHYSICS.items():
        m[k].opt.timestep=.002/sub
        m[k].opt.tolerance=tol
    feet={model.geom(k).id:i for i,k in enumerate(("FL","FR","RL","RR"))}
    trunk=model.body("trunk").id
    parent=[mj.MjData(model) for _ in range(N)]
    scratch=mj.MjData(model)
    geom=mj.MjData(model)
    shadow=[mj.MjData(model) for _ in range(N)]
    spec=int(mj.mjtState.mjSTATE_INTEGRATION)
    state=np.empty((N,mj.mj_stateSize(model,spec)))
    q0=t.tensor(initial[:19]); v0=t.tensor(initial[19:])
    q=q0.repeat(N,1);v=v0.repeat(N,1)
    for d in parent:
        d.qpos[:]=initial[:19];d.qvel[:]=initial[19:]
    ids=t.arange(N)+N*p
    serial=t.zeros_like(ids)
    # The same schedules and per-world independent normal draws across checkpoints.
    def commands():
        plan=fx.draw(2*ids,serial,760000+seed)
        plan[:,9]=t.tensor([1000.,0.,30.])[(ids+seed)%3]
        return plan
    plan=commands()
    steps=32 if trial else STARTS[-1]+32
    noise=t.stack([t.randn((steps,12),generator=t.Generator().manual_seed(7100000+seed*100+int(i)))
                   for i in ids],1)
    clock=t.zeros_like(ids)
    phase=plan[:,7].clone()
    last=t.zeros(N,12);prev=v[:,3:6].clone()
    gyro=t.zeros(N);heading=t.zeros(N);ref=q[:,:2].clone()
    history=fx.Evidence(N,"cpu");shaping=fx.Rewards(N,"cpu")
    scale=t.tensor([.18,.32,.4]*4)
    lo,hi=t.tensor(model.actuator_ctrlrange.T,dtype=t.float32)
    jl,jh=t.tensor(model.jnt_range[model.actuator_trnid[:,0]].T,dtype=t.float32)
    arrays={}
    def add(**items):
        for k,v in items.items():
            arrays.setdefault(k,[]).append(np.asarray(v).copy())
    resets=checks=0
    start=time.monotonic()
    for tick in range(steps):
        probe=trial or (tick//32*32 in STARTS)
        cmd=fx.command(plan,clock)
        nx=fx.command(plan,clock+1)
        x=fx.observation(q[:,7:]-q0[7:],v[:,6:],.5*(v[:,3:6]+prev),gyro,last,cmd,phase,"track")
        old=critic(x).flatten()
        mu=actor(x)
        raw=mu+noise[tick]*ls.exp()
        act=raw.tanh()
        ctrl=q0[7:]+scale*act
        ctrl[:,::3]+=plan[:,6,None]
        ctrl=ctrl.clamp(lo,hi)
        kin=[]
        for j,d in enumerate(parent):
            d.ctrl[:]=ctrl[j].numpy()
            d.xfrc_applied[trunk,2]=-float(plan[j,5])
            if probe:
                mj.mj_getState(model,d,state[j],spec)
                geom.qpos[:]=d.qpos;geom.qvel[:]=d.qvel
                kin.append(fx.predict_inputs(model,geom,feet))
        if probe:
            add(time=tick,state=state,kin=kin,cmd=cmd,nx=nx,clock=clock,plan=plan,serial=serial,
                q=q,v=v,obs=x,old=old,raw=raw,mu=mu,noise=noise[tick],ctrl=ctrl,prev=prev,
                hist=history.hist.transpose(0,1),sg=history.last,held=shaping.held,
                gyro=gyro,heading=heading,ref=ref,last=last,phase=phase)
        speed,omega,_=cmd.unbind(1)
        heading=heading+.02*omega
        ref=ref+.02*t.stack([speed*heading.cos(),speed*heading.sin()],1)
        phase=phase+fx.PHASE
        prev=v[:,3:6].clone()
        for k in (("L","F","Q","N","T","H") if probe else ("H",)):
            live=k=="H"
            ds=parent if live else shadow
            result=solve(m[k],PHYSICS[k][0],ds,scratch,feet,spec,state,not live)
            nq,nv,xy,f,native,after=result
            if probe and live and tick%8==0:
                repeat=solve(m[k],10,shadow,scratch,feet,spec,state,True)
                check(all(np.array_equal(a,b) for a,b in zip(result,repeat)),"restored H diverged")
                checks+=N
            args=(x,prev,act,last,phase,gyro,heading,ref,q0,jl,jh,cmd,nx,
                  history.hist,history.last,shaping.held,critic)
            row,nh,ns,ng=effect(nq,nv,xy,f,*args)
            if probe:
                add(**{k+"_"+b:v for b,v in row.items()})
                if k in ("L","H"):
                    alt=effect(nq,nv,xy,native,*args)[0]
                    add(**{k+"raw_"+b:alt[b] for b in ("parts","label","swap")})
            if live:
                history,shaping,gyro=nh,ns,ng
                q,v=nq,nv
        done=row["term"]
        last=act.clone()
        clock+=1
        if done.any():
            for j in t.where(done)[0].tolist():
                d=parent[j]
                mj.mj_resetData(model,d)
                d.qpos[:]=initial[:19];d.qvel[:]=initial[19:]
            resets+=int(done.sum())
            q[done]=q0;v[done]=v0
            history.reset(done);shaping.reset(done)
            serial[done]+=1
            plan[done]=commands()[done]
            phase[done]=plan[done,7];clock[done]=0
            heading[done]=0.;gyro[done]=0.;ref[done]=q0[:2]
            last[done]=0.;prev[done]=v0[3:6]
        if (tick+1)%64==0: print(name,tick+1,round(time.monotonic()-start,2),flush=True)
    a={k:np.stack(v) for k,v in arrays.items()}
    check(all(np.isfinite(v).all() for v in a.values()),"nonfinite observations")
    warnings=sum(w.number for d in [*parent,*shadow,scratch,geom] for w in d.warning)
    check(warnings==0,"MuJoCo warning")
    dst=root/("checks" if trial else "raw")/(name+".npz")
    with dst.with_suffix(".partial").open("xb") as f: np.savez_compressed(f,**a)
    check(not dst.exists(),"duplicate")
    dst.with_suffix(".partial").replace(dst)
    receipt=dict(schema="rf.world.input.v1",seed=seed,update=u,panel=p,trial=trial,design=digest(root/"design.json"),
                 source=digest(__file__),checkpoint=plan_spec["checkpoints"][str(seed)][str(u)],
                 torch=str(t.__version__),mujoco=mj.__version__,worlds=N,steps=steps,
                 parent_repeats=checks,probe_actions=int(a["obs"].shape[0]*N),resets=resets,warnings=warnings,
                 state_sha256=hashlib.sha256(a["state"].tobytes()).hexdigest(),file=digest(dst),
                 size=dst.stat().st_size,elapsed_s=time.monotonic()-start,
                 terminal={k:int(a[k+"_term"].sum()) for k in PHYSICS})
    save(root/("checks" if trial else "receipts")/(name+".json"),receipt)
    print("complete",name,receipt["elapsed_s"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("seed",type=int,choices=SEEDS)
    parser.add_argument("update",type=int,choices=UPDATES)
    parser.add_argument("panel",type=int,choices=(0,1))
    parser.add_argument("--trial",action="store_true")
    a=parser.parse_args()
    bind()
    with t.no_grad():
        collect(a.root,a.seed,a.update,a.panel,a.trial)
