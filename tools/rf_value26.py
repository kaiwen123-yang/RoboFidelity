"""CPU value-of-computation study. Ordered matched forks at full 512-world PPO batch size."""
from pathlib import Path
import json
import time
from unittest.mock import patch

from tools.rf_pool import check, read, sha
from tools.rf_reconcile26 import GPU
from robofidelity import value26 as rules

AGES=(64,256,448)
DT=(.4,1.)
TRAIN=tuple(range(2319001,2319009))
TEST=tuple(range(2319025,2319041))
ROUNDS=3


def parent(root,seed):
    return root.parent/"long23"/f"train/b{1 if seed in TRAIN else 2}-tile02/p0"/str(seed)


def jobs(root):
    out={}
    base=root.parent
    for phase,seeds in (("calibrate",TRAIN),("test",TEST)):
        for age in AGES:
            for dt in DT:
                suffix=f"{age}-{round(10*dt)}"
                ids=[]
                for seed in seeds:
                    key=f"{phase}-{suffix}-{seed}"
                    file=parent(root,seed)/f"update-{age:06d}.pt"
                    group="b1-tile02" if seed in TRAIN else "b2-tile02"
                    manifest=read(base/f"long23/receipts/{group}.json")
                    h=sha(file)
                    check(manifest["plan"]==GPU and h==manifest["models"][str(seed)]["ck"][str(age)],"checkpoint")
                    out[key]=dict(kind=phase,cpu=True,python="py40",age=age,dt=dt,seed=seed,
                                  parent=h,needs=[] if phase=="calibrate" else ["fit-"+suffix])
                    ids.append(key)
                if phase=="calibrate":
                    out["fit-"+suffix]=dict(kind="fit",cpu=True,python="py40",age=age,dt=dt,needs=ids)
    return out


def fit(root,job):
    import numpy as np
    import torch as t
    t.set_num_threads(1)
    xs,ys=[],[]
    for key in job["needs"]:
        file=root/"runs"/key/"pairs.npz"
        info=read(root/"receipts"/(key+".json"))
        check(info["features"]==sha(file) and info["job"]["seed"] in TRAIN,"out of sample")
        with np.load(file,allow_pickle=False) as z:
            x=t.from_numpy(z["x"]).double()
            y=t.from_numpy(z["label"]).double()
        check(x.shape==(32*512,len(rules.NAMES)) and len(y)==len(x),"rows")
        # Equal weight per parent. Use a signed transform, not a probability of failure.
        y=t.asinh(y/y.abs().mean().clamp_min(1e-12))
        xs.append(x)
        ys.append(t.stack((y.abs(),y),1))
    x=t.cat(xs)
    y=t.cat(ys)
    mean=x.mean(0)
    sd=x.std(0).clamp_min(1e-6)
    A=rules.expand(((x-mean)/sd).clamp(-6,6))
    centered=A-A.mean(0)
    coef=t.linalg.solve(centered.T@centered/len(x)+.03*t.eye(A.shape[1],dtype=A.dtype),
                        centered.T@(y-y.mean(0))/len(y))
    check(bool(t.isfinite(coef).all()),"invalid fit")
    return dict(eligible=True,n=len(x),parents=list(TRAIN),columns=rules.NAMES,
                model=dict(mean=mean.tolist(),sd=sd.tolist(),magnitude=coef[:,0].tolist(),
                           signed=coef[:,1].tolist()),penalty=.03)


def inputs(root,job,lib):
    from tools import rf_cpu_lane as lane
    lane.bind(lib)
    t=lane.t
    n=rules.WORLDS
    seed,age=job["seed"],job["age"]
    path=parent(root,seed)/f"update-{age:06d}.pt"
    check(sha(path)==job["parent"],"parent drift")
    ck=t.load(path,map_location="cpu",weights_only=True)
    check(ck["seed"]==seed and ck["update"]==age and ck["protocol"]["training_worlds"]==n
          and ck["protocol"]["dt_ms"]==.2 and all(int(r["step"])==age*32
          for r in ck["optimizer"]["state"].values()),"Adam time")
    net=lane.Learner(ck=ck)
    gen=t.Generator().manual_seed(2600000000+seed*1000+age)
    env=lane.Task(n,seed+2600000)
    # All branches have the same warm-up at 0.2 ms. This is a regenerated CPU state.
    env.clock=(t.rand(n,generator=gen)*600).long()
    env.horizon.fill_(600)
    env.phase=env.plan[:,7]+lane.PHASE*env.clock
    high=lane.physics(.2,engine=True)
    low=lane.physics(job["dt"],engine=True)
    env.rollout(net,t.randn(16,n,12,generator=gen),high,record=False)
    noise=t.randn(32,n,12,generator=gen)
    perms=[lane.orders(gen,32*n) for _ in range(ROUNDS)]
    random=t.rand(32,n,generator=gen)
    return lane,net,env,noise,perms,random,high,low


def fork(env,net,lane,start,noise,random,high,low,job,mode,model=None):
    import torch as t
    plant=env.p
    env.restore(start)
    plant.count[:]=0
    base=plant.act
    names=[]
    costs=[]
    phi=[]
    def step(how,ctrl,down):
        j=len(names)
        tic=time.perf_counter()
        if mode!="low":
            x=rules.fields(env.q,env.v,t.as_tensor(ctrl,dtype=t.float32),env.hist.hist,
                      env.hist.last,env.shape.held,lane.command(env.plan,env.clock),env.clock,
                      job["age"],j,noise[j])
            if mode=="high":
                phi.append(x)
        if mode in ("high","low"):
            mask=t.full((512,),mode=="high")
        else:
            ranks=random[j] if mode=="random" else rules.rank(x,mode,model)
            check(bool(t.isfinite(ranks).all()),"nonfinite rank")
            mask=rules.select(ranks[None])[0]
        names.append(mask)
        costs.append(time.perf_counter()-tic)
        if mode in ("high","low"):
            return base(high if mode=="high" else low,ctrl,down)
        # The native step writes only live worlds. Neither subset resets the other's history.
        base(high,ctrl,down,mask.numpy())
        return base(low,ctrl,down,(~mask).numpy())
    tic=time.perf_counter()
    with patch.object(plant,"act",step):
        b=lane.batch(env.rollout(net,noise,high))
    elapsed=time.perf_counter()-tic
    import hashlib
    masks=t.stack(names)
    n={"high":512,"low":0}.get(mode,rules.QUOTA)
    check(masks.shape==(32,512) and (masks.sum(1)==n).all(),"private request count")
    steps=(n*10+(512-n)*low[1])*320
    check(int(plant.count[1])==steps and not plant.warnings(),"physics coverage")
    return b,dict(selection_s=sum(costs),rollout_s=elapsed,high_per_action=n,substeps=steps,
                  newton=int(plant.count[0]),mask=hashlib.sha256(masks.numpy().tobytes()).hexdigest(),
                  fall=int(b["fall"].sum()),bad=int(b["bad"].sum()),reward=float(b["r"].mean()),
                  swaps=int(b["swap"].sum())), t.cat(phi) if phi else None


def effects(net,initial,lane,batch,orders,reference,worlds=512):
    import torch as t
    net.back(initial)
    lane.update(net,batch,orders,worlds)
    vec=net.vector()
    with t.no_grad():
        mu=net.actor(reference)
        sigma=net.logstd.detach().clone()
        state=t.cat([p.detach().flatten() for p in net.params])
        m=t.cat([net.opt.state[p]["exp_avg"].flatten() for p in net.params])
        v=t.cat([net.opt.state[p]["exp_avg_sq"].flatten() for p in net.params])
    net.back(initial)
    return vec,mu,sigma,state,m,v


def delta(h,b,start):
    import torch as t
    with t.no_grad():
        kl=(b[2]-h[2]+((2*h[2]).exp()+(h[1]-b[1]).square())/(2*(2*b[2]).exp())-.5).double()
        p=(b[0]-h[0]).double()
        den=(h[0]-start).double().square().sum()
        return dict(actor_sse=float(p.square().sum()),ref_norm_sq=float(den),
                    relative=float(p.square().sum()/(den+1e-24)),kl=float(kl.sum(1).mean()),
                    total_l2=float((h[3]-b[3]).norm()),adam_m=float((h[4]-b[4]).norm()),
                    adam_v=float((h[5]-b[5]).norm()))


def measure(root,folder,job):
    if job["kind"]=="fit":
        return fit(root,job)
    import hashlib
    import numpy as np
    import torch as t
    lane,net,env,noise,perms,random,high,low=inputs(root,job,root.parent/"next22/lib")
    start=env.snapshot()
    initial=net.keep()
    base=net.vector()
    def run(mode,model=None):
        return fork(env,net,lane,start,noise,random,high,low,job,mode,model)
    ref,refrow,x=run("high")
    cheap,cheaprow,_=run("low")
    label,norm=rules.projected(net,ref,cheap)
    shared=dict(physics="MuJoCo CPU 4.0.0",ref=refrow,low=cheaprow,projection_norm_sq=norm,
                seed=job["seed"],age=job["age"],noise=hashlib.sha256(noise.numpy().tobytes()).hexdigest(),
                state=hashlib.sha256(start["phys"].numpy().tobytes()).hexdigest())
    if job["kind"]=="calibrate":
        file=folder/"pairs.npz"
        np.savez_compressed(file,x=x.numpy(),label=label.numpy())
        return dict(**shared,eligible=True,features=sha(file))
    check(job["seed"] in TEST and job["seed"] not in TRAIN,"development split")
    source=root/"receipts"/(job["needs"][0]+".json")
    frozen=read(source)
    check(frozen["parents"]==list(TRAIN) and frozen["columns"]==list(rules.NAMES)
          and all(frozen["job"][k]==job[k] for k in ("dt","age")),"fit boundary")
    model={k:t.tensor(v,dtype=t.float64) for k,v in frozen["model"].items()}
    probe=ref["x"][::4].clone()
    exact=[effects(net,initial,lane,ref,o,probe) for o in perms]
    repeat=effects(net,initial,lane,ref,perms[0],probe)
    check(all(t.equal(v,r) for v,r in zip(exact[0],repeat,strict=True)),"same order noise floor")
    table={}
    for mode in ("low",*rules.MODES):
        b,s,_=(cheap,cheaprow,None) if mode=="low" else run(mode,model)
        changes={}
        for key in ("r","value","adv","boot","label","x"):
            changes[key]=float((b[key]-ref[key]).double().square().mean().sqrt())
        for key in ("swap","term","done","lock"):
            changes[key]=int((b[key]!=ref[key]).sum())
        scores=[delta(h,effects(net,initial,lane,b,o,probe),base) for o,h in zip(perms,exact,strict=True)]
        table[mode]=dict(physical=s,rms_or_flips=changes,orders=scores)
    return dict(**shared,eligible=True,results=table,frozen=sha(source),
                shuffle_vs_reference=[delta(exact[0],z,base) for z in exact[1:]],
                scope="32 actions, 512 worlds, 32 Adam steps for each of three orders. No E12 or GPU timing.")
