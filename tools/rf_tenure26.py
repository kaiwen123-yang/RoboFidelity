"""Go2. Change the duration of a private request while keeping the same total high-precision budget."""
from __future__ import annotations

import hashlib
import time
from unittest.mock import patch
from tools import rf_value26 as v, rf_opportunity26 as opp
from tools.rf_pool import check,read,sha
from tools.rf_reconcile26 import GPU
from robofidelity import value26 as rule

MECHANISM="89de1c87eb8feb0063b595adf0a4e8a96957907bbaa412fd552ce753b51b2896"
CASES=tuple(range(2319025,2319049))
AGES=(448,256,64)
CODES=(4,10)
ARMS=("low","periodic","random1","event1","random8","walk8","value8","random32","walk32","value32","project32")


def design():
    out={}
    for u in AGES:
        fits={}
        for code in CODES:
            cal=[]
            for seed in v.TRAIN:
                k=f"label-{u}-{code}-{seed}"
                out[k]=dict(kind="label",age=u,seed=seed,dt=code/10)
                cal.append(k)
            k=f"fit-{u}-{code}"
            out[k]=dict(kind="fit",age=u,dt=code/10,needs=cal)
            fits[str(code)]=k
        for s in CASES:
            k=f"branches-{s}-{u}"
            out[k]=dict(kind="paired",age=u,seed=s,dt=.4,needs=list(fits.values()))
            if u==448:
                for o in range(v.ROUNDS):
                    out[f"screen-{s}-{o}"]=dict(kind="screen",order=o,seed=s,needs=[k])
    return {k:dict(r,cpu=True,python="py40") for k,r in out.items()}


def jobs(root):
    old=root.parent/"mechanism26"
    end=read(old/"lanes-complete.json")
    check(sha(old/"plan.json")==end["plan"]==MECHANISM and set(end["states"].values())=={"done"},"prior diagnostics")
    out=design()
    source={b:read(root.parent/f"long23/receipts/b{b}-tile02.json") for b in (1,2)}
    for r in out.values():
        if r["kind"] in ("label","paired"):
            seed,u=r["seed"],r["age"]
            ref=source[1 if seed in v.TRAIN else 2]
            ck=v.parent(root,seed)/f"update-{u:06d}.pt"
            r["parent"]=sha(ck)
            check(ref["verified"] and ref["plan"]==GPU and r["parent"]==ref["models"][str(seed)]["ck"][str(u)],"parent")
    return out


def features(lane,env,ctrl,job,j,z):
    t=lane.t
    cmd=lane.command(env.plan,env.clock)
    x=rule.fields(env.q,env.v,t.as_tensor(ctrl,dtype=t.float32),env.hist.hist,
                  env.hist.last,env.shape.held,cmd,env.clock,job["age"],j,z)
    extra=t.stack((cmd[:,0],cmd[:,1],cmd[:,1].abs(),(env.hist.last!=0).float(),
                   env.v[:,5]-cmd[:,1],env.phase.sin(),env.phase.cos(),env.gyro.abs()),1)
    return t.cat((x.float(),extra.float()),1)


def clipped_rows(lane,b,begin,length):
    a=512*begin
    z=512*(begin+length)
    return list(zip(*[b[k][a:z].reshape(length,512,*b[k].shape[1:]) for k in lane.NAMES],strict=True))


def label(root,folder,job):
    import numpy as np
    lane,net,env,noise,_,rand,hi,lo=v.inputs(root,job,root.parent/"next22/lib")
    t=lane.t
    start=env.snapshot()
    keys=[]
    xs=[]
    act=env.p.act
    ticks=[]
    def observe(how,ctrl,down):
        j=len(ticks)
        if j%8==0:
            xs.append(features(lane,env,ctrl,job,j,noise[j]))
        ticks.append(j)
        return act(how,ctrl,down)
    with patch.object(env.p,"act",observe):
        raw=[]
        for part in noise.split(8):
            # Before observe() and before the lagged gyro is updated for this control interval.
            keys.append(env.snapshot())
            raw.extend(env.rollout(net,part,hi))
        h=lane.batch(raw)
    check(not env.p.warnings() and len(keys)==4,"parent capture")
    l,low_info,_=v.fork(env,net,lane,start,noise,rand,hi,lo,job,"low")
    p,_=rule.projected(net,h,l)
    def energy(a,b):
        return (a["value"]-b["value"]).double().square().reshape(-1,512).mean(0)
    y32=t.stack((energy(h,l),p.abs().reshape(32,512).mean(0)),1)
    y8=[]
    for j,state in enumerate(keys):
        at=8*j
        env.restore(state)
        sample=lane.batch(env.rollout(net,noise[at:at+8],lo))
        check(not env.p.warnings(),"8-step rollout")
        exact=lane.batch(clipped_rows(lane,h,at,8))
        env.restore(state)
        repeat=lane.batch(env.rollout(net,noise[at:at+8],hi))
        check(all(t.equal(repeat[k],q) for k,q in exact.items()),"high replay")
        if j==0:
            check(all(t.equal(sample[k],q) for k,q in lane.batch(clipped_rows(lane,l,0,8)).items()),"low prefix")
        y8.append(energy(exact,sample))
    file=folder/"labels.npz"
    np.savez_compressed(file,x=t.stack(xs).numpy(),y8=t.stack(y8).numpy(),y32=y32.numpy())
    return dict(eligible=True,sha256=sha(file),shape=list(xs[0].shape),low=low_info)


def basis(x):
    import torch as t
    return t.cat((x,x.square(),x[:,0:1]*x[:,1:],x[:,10:11]*x[:,1:]),1)


def fit(root,job):
    import numpy as np
    import torch as t
    t.set_num_threads(1)
    bank=[]
    seeds=[]
    for k in job["needs"]:
        p=root/"runs"/k/"labels.npz"
        r=read(root/"receipts"/(k+".json"))
        check(sha(p)==r["sha256"] and all(r["job"][key]==job[key] for key in ("age","dt")),"labels")
        seeds.append(r["job"]["seed"])
        with np.load(p,allow_pickle=False) as z:
            x,y8,y32=(t.from_numpy(z[n]).double() for n in ("x","y8","y32"))
            check(x.shape==(4,512,28) and y8.shape==(4,512) and y32.shape==(512,2),"coverage")
            bank.append((x,y8,y32))
    check(tuple(seeds)==v.TRAIN and set(CASES).isdisjoint(seeds),"split")
    def solve(xs,ys):
        x=t.cat(xs)
        y=t.cat([t.log1p(z/z.mean(0).clamp_min(1e-14)) for z in ys])
        mean=x.mean(0)
        sd=x.std(0).clamp_min(1e-6)
        m=basis(((x-mean)/sd).clamp(-5,5))
        m=m-m.mean(0)
        beta=t.linalg.solve(m.T@m/len(x)+.03*t.eye(m.shape[1],dtype=x.dtype),m.T@(y-y.mean(0))/len(x))
        check(t.isfinite(beta).all(),"parameters")
        return dict(mean=mean.tolist(),sd=sd.tolist(),beta=beta.tolist(),n=len(x))
    f8=solve([x.flatten(0,1) for x,_,_ in bank],[y.reshape(-1,1) for _,y,_ in bank])
    f32=solve([x[0] for x,_,_ in bank],[y for _,_,y in bank])
    return dict(eligible=True,models={"8":f8,"32":f32},parents=seeds)


def duration(name):
    if name=="periodic":
        return 1
    check(name in ARMS and name!="low","rule")
    return int(name.lstrip("abcdefghijklmnopqrstuvwxyz"))


def mask(t,arm,x,uniform,j,seed,models):
    if arm=="periodic":
        return t.full((512,),j%4==seed%4)
    if arm.startswith("random"):
        rank=uniform
    elif arm=="event1":
        rank=rule.rank(x,"event")
    elif arm.startswith("walk"):
        rank=2*x[:,0]+uniform
    else:
        f=models[duration(arm)]
        z=basis(((x.double()-f["mean"])/f["sd"]).clamp(-5,5))
        rank=z@f["beta"][:,int(arm=="project32")]
    check(bool(t.isfinite(rank).all()),"score")
    return rule.select(rank[None])[0]


def simulate(lane,net,env,start,noise,random,hi,lo,job,arm,models):
    t=lane.t
    env.restore(start)
    p=env.p
    p.count[:]=0
    act=p.act
    roster=[]
    times=[]
    stride=duration(arm)
    def route(how,ctrl,down):
        j=len(roster)
        tic=time.perf_counter()
        if j%stride:
            take=roster[-1]
        else:
            x=None
            if not (arm.startswith("random") or arm=="periodic"):
                x=features(lane,env,ctrl,job,j,noise[j])
            take=mask(t,arm,x,random[j],j,job["seed"],models)
        roster.append(take)
        times.append(time.perf_counter()-tic)
        if arm=="periodic":
            return act(hi if bool(take[0]) else lo,ctrl,down)
        act(hi,ctrl,down,take.numpy())
        return act(lo,ctrl,down,(~take).numpy())
    tic=time.perf_counter()
    with patch.object(p,"act",route):
        b=lane.batch(env.rollout(net,noise,hi))
    elapsed=time.perf_counter()-tic
    m=t.stack(roster)
    check(len(m)==32 and int(m.sum())==32*128 and not p.warnings(),"quota")
    check(arm=="periodic" or bool((m.sum(1)==128).all()),"private budget")
    check(int(p.count[1])==320*(1280+384*lo[1]),"substeps")
    return b,dict(newton=int(p.count[0]),substeps=int(p.count[1]),rollout_s=elapsed,
                  selection_s=sum(times),mask=hashlib.sha256(m.numpy().tobytes()).hexdigest(),
                  replacements=int((m[1:]&~m[:-1]).sum())),m


def paired(root,folder,job):
    lane,net,env,noise,orders,rand,hi,lo=v.inputs(root,job,root.parent/"next22/lib")
    t=lane.t
    start,ck,w=env.snapshot(),net.keep(),net.vector()
    h,ref,_=v.fork(env,net,lane,start,noise,rand,hi,lo,job,"high")
    probe=h["x"][::4].clone()
    vectors=[{} for _ in orders]
    def update(key,b):
        rows=[]
        for j,o in enumerate(orders):
            z=v.effects(net,ck,lane,b,o,probe)
            if job["age"]==448:
                vectors[j][key]=z[0].clone()
            rows.append(z)
        return rows
    exact=update("high",h)
    table,models_sha={},{}
    for k,code in zip(job["needs"],CODES,strict=True):
        path=root/"receipts"/(k+".json")
        r=read(path)
        check(r["parents"]==list(v.TRAIN) and job["seed"] in CASES and r["job"]["age"]==job["age"]
              and r["job"]["dt"]==code/10,"training split")
        models_sha[code]=sha(path)
        models={int(n):{a:t.tensor(vv,dtype=t.float64) for a,vv in f.items() if a!="n"} for n,f in r["models"].items()}
        lo=lane.physics(code/10,engine=True)
        cheap,low_info,_=v.fork(env,net,lane,start,noise,rand,hi,lo,job,"low")
        for arm in ARMS:
            tag=f"{code}-{arm}"
            if arm=="low":
                b,info=cheap,low_info
            else:
                b,info,m=simulate(lane,net,env,start,noise,rand,hi,lo,job,arm,models)
                if duration(arm)==32:
                    check(not opp.consistency(t,h,cheap,b,m[0],lane.NAMES),"full trajectory identity")
            z=update(tag,b)
            metrics=[v.delta(a,q,w) for a,q in zip(exact,z,strict=True)]
            table[tag]=dict(metrics=metrics,physical=info,flips=int((h["swap"]!=b["swap"]).sum()),
                            value_sse=float((b["value"]-h["value"]).double().square().mean()),
                            term=int((h["term"]!=b["term"]).sum()))
            print(tag,table[tag]["flips"],info["substeps"],flush=True)
    files={}
    if job["age"]==448:
        for j,actors in enumerate(vectors):
            p=folder/f"order-{j}.pt"
            t.save(actors,p)
            files[str(j)]=sha(p)
    return dict(eligible=True,table=table,reference=ref,models_sha=models_sha,actors=files,
                scope="Private pre-solve assignments. No high rollout or future labels in decisions. CPU only.")


def measure(root,folder,job):
    if job["kind"]=="screen":
        return opp.screen(root,job)
    if job["kind"]=="fit":
        return fit(root,job)
    if job["kind"]=="paired":
        return paired(root,folder,job)
    return label(root,folder,job)
