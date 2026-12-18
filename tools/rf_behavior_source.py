"""Paired counterfactual labels. Change one decision, then follow the same policy for 15 more decisions."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import os
import sys
import time
import traceback
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st
from tools.rf_world_state import DEV,TEST,UPDATES,STARTS,check,load,digest,save,key

INDICES=[32*i+j for i in range(5) for j in (0,8,16,24)]
HORIZON=16
FIELDS=("move","stop","restart","tilt","fall","limit","exchange","locked","position","lateral")


def cases():
    return [(s,u,p) for s in DEV for u in UPDATES for p in (0,1)]+[
           (s,u,p) for s in TEST for u in (128,320,448) for p in (2,3)]


def advance(z,model,actor,initial,arm):
    import torch as t
    import numpy as np
    import copy
    fx=st.fx;mj=st.mj
    n=len(z["q"])
    feet={model.geom(k).id:i for i,k in enumerate(("FL","FR","RL","RR"))}
    trunk=model.body("trunk").id
    spec=int(mj.mjtState.mjSTATE_INTEGRATION)
    first=copy.copy(model)
    sub,tol=st.PHYSICS[arm]
    first.opt.timestep=.002/sub;first.opt.tolerance=tol
    ds=[mj.MjData(model) for _ in range(n)]
    scratch=mj.MjData(model)
    hist=fx.Evidence(n,"cpu");shape=fx.Rewards(n,"cpu")
    hist.hist.copy_(z["hist"].transpose(0,1));hist.last.copy_(z["sg"]);shape.held.copy_(z["held"])
    phase=z["phase"].clone();gyro=z["gyro"].clone();heading=z["heading"].clone()
    q0=t.tensor(initial[:19]);scale=t.tensor([.18,.32,.4]*4)
    lo,hi=t.tensor(model.actuator_ctrlrange.T,dtype=t.float32)
    jl,jh=t.tensor(model.jnt_range[model.actuator_trnid[:,0]].T,dtype=t.float32)
    state=z["state"].numpy()
    plan=z["plan"];q=z["q"];v=z["v"]
    alive=t.ones(n,dtype=t.bool)
    previous=z["prev"]
    last=z["last"]
    rows=[]
    for j in range(HORIZON):
        clock=z["clock"]+j
        cmd=fx.command(plan,clock)
        if j==0:
            check(t.equal(cmd,z["cmd"]),"old command")
            action=z["raw"].tanh()
        else:
            obs=fx.observation(q[:,7:]-q0[7:],v[:,6:],.5*(v[:,3:6]+previous),gyro,last,cmd,phase,"track")
            action=actor(obs).tanh()
            ctrl=q0[7:]+scale*action
            ctrl[:,::3]+=plan[:,6,None]
            ctrl=ctrl.clamp(lo,hi).numpy()
            for i,d in enumerate(ds):
                d.ctrl[:]=ctrl[i]
                d.xfrc_applied[trunk,2]=-float(plan[i,5])
        previous=v[:,3:6].clone()
        q,v,xy,f,_,_=st.solve(first if j==0 else model,sub if j==0 else 10,ds,scratch,feet,spec,state,j==0)
        if not j:
            check(t.equal(q,z[arm+"_q"]) and t.equal(v,z[arm+"_v"]) and
                  t.equal(f.transpose(0,1),z[arm+"_force"]),"initial solve mismatch")
        moving=cmd[:,0]>0
        stopped=~moving
        heading+=.02*cmd[:,1]
        gyro+=.02*(v[:,5]-cmd[:,1])
        phase+=fx.PHASE
        c,s=heading.cos(),heading.sin()
        speed=c*v[:,0]+s*v[:,1]
        up=1.-2*(q[:,4].square()+q[:,5].square())
        fall=(q[:,2]<.12)|(up<.36)
        limit=((q[:,7:]<jl)|(q[:,7:]>jh)).any(1)
        term=fall|limit
        _,_,sw,_=hist.read(f,moving)
        _,locked=shape.compute(stopped,xy,sw,term)
        resume=(clock>=plan[:,4])&(clock<plan[:,4]+50)
        move=(cmd[:,0]*.50-speed).clamp(min=0.,max=.3)/.1*moving
        stop=(xy.norm(dim=-1)>.05).float().mean(0)*stopped
        start=(cmd[:,0]*.80-speed).clamp(min=0.,max=.3)/.1*resume
        tilt=(1-up).clamp(0,1)
        row=t.stack((move,stop,start,tilt,fall.float(),limit.float(),sw,locked.float(),
                     speed,(-s*v[:,0]+c*v[:,1]).abs()),-1)
        rows.append(row*alive[:,None])
        alive &= ~term
        last=action
    check(not sum(w.number for d in (*ds,scratch) for w in d.warning),"warning")
    out=t.stack(rows,1)
    check(t.isfinite(out).all(),"invalid diagnostic")
    return out.numpy()


def run(root,s,u,p):
    import torch as t
    import numpy as np
    st.bind()
    check((s,u,p) in cases(),"input")
    path=root.parent/("worlds18" if s in DEV else "gain18")
    k=key(s,u,p)
    trace=path/"raw"/(k+".npz")
    receipt=path/"receipts"/(k+".json")
    index=load(path/("states.json" if s in DEV else "collect.json"))
    check(digest(receipt)==index["records"][k] and digest(trace)==load(receipt)["file"],"input hash")
    a=st.networks(path,s,u)[0]
    start=time.monotonic()
    model,initial=st.fx.fresh()
    with np.load(trace,allow_pickle=False) as arr:
        # 20 time points, 16 worlds each. Every one has an identical pre-solve prefix.
        z={name:t.from_numpy(arr[name][INDICES].reshape(-1,*arr[name].shape[2:])) for name in arr.files
           if name!="time"}
    results={}
    with t.no_grad():
        for arm in ("H","N","T","L","Q"):
            results[arm]=advance(z,model,a,initial,arm)
            print(k,arm,round(time.monotonic()-start,2),flush=True)
    dst=root/"calibration"/(k+".npz")
    with dst.with_suffix(".pending").open("xb") as f:np.savez_compressed(f,**results)
    dst.with_suffix(".pending").replace(dst)
    save(dst.with_suffix(".json"),dict(schema="rf.behavior.continuation.v1",seed=s,update=u,panel=p,
         source=digest(__file__),input=digest(receipt),output=digest(dst),indices=INDICES,fields=FIELDS,
         horizon=HORIZON,seconds=time.monotonic()-start))


def batch(root):
    (root/"calibration").mkdir(exist_ok=True)
    def one(args):
        k=key(*args)
        path=root/"calibration"/(k+".json")
        if not path.exists():
            with (root/"log"/("cpu-"+k+".txt")).open("xb") as out:
                subprocess.run([sys.executable,"-u","-B",__file__,str(root),"--case",*map(str,args)],
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        check(load(path)["source"]==digest(__file__) and load(path)["output"]==digest(path.with_suffix(".npz")),"output")
        return digest(path)
    begin=time.time();rows={};failed=[]
    with ThreadPoolExecutor(max_workers=16) as pool:
        todo={pool.submit(one,x):key(*x) for x in cases()}
        for f in as_completed(todo):
            k=todo[f]
            try:
                rows[k]=f.result()
                print("verified",len(rows),k,time.time(),flush=True)
            except Exception:
                traceback.print_exc();failed.append(k)
    save(root/"calibration.json",dict(start=begin,end=time.time(),records=rows,failed=failed,source=digest(__file__)))
    check(not failed and len(rows)==56,"failed CPU jobs")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--case",nargs=3,type=int)
    a=cli.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","only CPU")
    if a.case:run(a.root,*a.case)
    else:batch(a.root)
