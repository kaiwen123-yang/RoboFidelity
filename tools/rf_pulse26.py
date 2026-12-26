"""Pulse interventions. Return every low action to the exact same parent as the high one."""
from __future__ import annotations
from pathlib import Path
from unittest.mock import patch
import hashlib
import time

from tools.rf_pool import check,sha,read
from tools.rf_reconcile26 import GPU
from tools import rf_value26 as prior
from robofidelity import pulse26 as rule
from robofidelity import value26

TRAIN=prior.TRAIN
TEST=tuple(range(2319009,2319021))
AGES=(256,448)
MODES=("random","event","gap","td","actor")
DEX="fc1134616900ce567c45191e21b24ecca3644fa3800044fb0328b15ebead89d1"


def folder(root,s):
    return root.parent/"long23"/"train/b1-tile02/p0"/str(s)


def jobs(root):
    check(sha(root.parent/"dex26/plan.json")==DEX,"CPU handoff")
    ref=read(root.parent/"long23/receipts/b1-tile02.json")
    check(ref["plan"]==GPU and not set(TEST)&set(TRAIN),"input")
    out={}
    for u in AGES:
        for phase,seeds in (("labels",TRAIN),("holdout",TEST)):
            for s in seeds:
                ck=folder(root,s)/f"update-{u:06d}.pt"
                h=sha(ck)
                check(h==ref["models"][str(s)]["ck"][str(u)],"training parent")
                out[f"{phase}-{u}-{s}"]=dict(kind=phase,seed=s,age=u,dt=.4,cpu=True,python="py40",parent=h,
                     hold=["../dex26/lanes-complete.json#plan","==",DEX],
                     needs=[] if phase=="labels" else [f"fit-{u}-4",f"fit-{u}-10"])
            if phase=="labels":
                for low in (4,10):
                    out[f"fit-{u}-{low}"]=dict(kind="fit",cpu=True,age=u,code=low,python="py40",
                                               needs=[f"labels-{u}-{s}" for s in TRAIN])
    return out


def fidelity(features,lane,env):
    """Check predicted positions and speeds against native Jacobians on independent scratch data."""
    import numpy as np
    pos,vel=features.motion(env.q,env.v)
    m=lane.MODEL
    d=lane.mj.MjData(m)
    diff=[]
    for i in range(0,512,31):
        d.qpos[:]=env.q[i].numpy()
        d.qvel[:]=env.v[i].numpy()
        lane.mj.mj_forward(m,d)
        for l,g in enumerate(features.ids):
            jac=np.empty((3,m.nv))
            lane.mj.mj_jacGeom(m,d,jac,None,g)
            diff.append([np.max(abs(d.geom_xpos[g]-pos[i,l].numpy())),np.max(abs(jac@d.qvel-vel[i,l].numpy()))])
    worst=np.max(diff,axis=0)
    check(worst[0]<5e-6 and worst[1]<1e-4,"pre-solve foot feature drift")
    return worst.tolist()


def pre(lane,env,net,z,features,age,j):
    t=lane.t
    with t.no_grad():
        cmd=lane.command(env.plan,env.clock)
        x=env.observe(cmd)
        action=(net.actor(x)+z*net.logstd.exp()).tanh()
        ctrl=lane.Q0[7:]+lane.SCALE*action
        ctrl[:,::3]+=env.plan[:,6,None]
        return features(env,j,cmd,z,ctrl.clamp(lane.LO,lane.HI),age)


def paired(lane,env,net,noise,features,age,hi,lo):
    t=lane.t
    x=[]
    decisions=[]
    data={k:[] for k in lo}
    for j in range(32):
        start=env.snapshot()
        x.append(pre(lane,env,net,noise[j],features,age,j))
        low={}
        for k,setting in lo.items():
            low[k]=env.rollout(net,noise[j:j+1],setting)[0]
            check(not env.p.warnings(),"warning in pulse")
            env.restore(start)
        high=env.rollout(net,noise[j:j+1],hi)[0]
        check(not env.p.warnings(),"warning in reference")
        decisions.append(high)
        for k,cheap in low.items():
            data[k].append(rule.labels(net,high,cheap))
    fields={k:tuple(t.cat(v) for v in zip(*rows,strict=True)) for k,rows in data.items()}
    return lane.batch(decisions),t.cat(x),fields


def fit(root,job):
    import torch as t
    import numpy as np
    t.set_num_threads(1)
    x,y=[],[]
    for k in job["needs"]:
        src=root/"runs"/k/"pulses.npz"
        r=read(root/"receipts"/(k+".json"))
        check(r["file"]==sha(src) and r["job"]["seed"] in TRAIN,"fit boundary")
        with np.load(src,allow_pickle=False) as z:
            x.append(t.tensor(z["x"],dtype=t.float64))
            m=t.tensor(z[f"y{job['code']}"],dtype=t.float64)
            y.append(t.log1p(m/m.mean(0).clamp_min(1e-16)))
    return dict(eligible=True,model=rule.train(t.cat(x),t.cat(y)),train=TRAIN,inputs=sum(len(q) for q in x))


def capture(x,y,details,model,random):
    import torch as t
    ys=y.reshape(32,512,2).double()
    def shares(m):
        val=ys*m[:,:,None]
        return dict(energy=(val.sum((0,1))/ys.sum((0,1)).clamp_min(1e-16)).tolist(),
                    flips=int((details[:,2]*m.flatten()).sum()))
    table={}
    for k in (*MODES,"post_td","post_actor"):
        s=random if k=="random" else (ys[:,:,int(k=="post_actor")] if k.startswith("post")
                                     else rule.scores(x,k,model).view(32,512))
        table[k]=shares(value26.select(s))
    return table


def mixed(lane,env,start,net,z,hi,low,random,features,age,mode,model):
    t=lane.t
    env.restore(start)
    plant=env.p
    plant.count[:]=0
    base=plant.act
    masks=[]
    selection=[]
    def action(how,ctrl,down):
        j=len(masks)
        tic=time.perf_counter()
        if mode=="random":
            score=random[j]
        else:
            cmd=lane.command(env.plan,env.clock)
            x=features(env,j,cmd,z[j],t.as_tensor(ctrl,dtype=t.float32),age)
            score=rule.scores(x,mode,model)
        check(bool(t.isfinite(score).all()),"invalid model")
        mask=value26.select(score[None])[0]
        masks.append(mask)
        selection.append(time.perf_counter()-tic)
        base(hi,ctrl,down,mask.numpy())
        return base(low,ctrl,down,(~mask).numpy())
    with patch.object(plant,"act",action):
        b=lane.batch(env.rollout(net,z,hi))
    take=t.stack(masks)
    check(take.shape==(32,512) and (take.sum(1)==128).all() and
          int(plant.count[1])==320*(1280+384*low[1]) and not plant.warnings(),"physical work")
    return b,dict(mask=hashlib.sha256(take.numpy().tobytes()).hexdigest(),selection_s=sum(selection),
                  substeps=int(plant.count[1]),newton=int(plant.count[0]))


def measure(root,dest,job):
    if job["kind"]=="fit":
        return fit(root,job)
    import torch as t
    import numpy as np
    with patch.object(prior,"parent",folder):
        lane,net,env,noise,orders,random,high,cheap=prior.inputs(root,job,root.parent/"next22/lib")
    low={4:cheap,10:lane.physics(1.,engine=True)}
    features=rule.Features(lane.MODEL)
    start=env.snapshot()
    initial=net.keep()
    origin=net.vector()
    diagnostics=fidelity(features,lane,env)
    ref,x,targets=paired(lane,env,net,noise,features,job["age"],high,low)
    summary={str(k):dict(mean=y.double().mean(0).tolist(),events=z[:,2:].sum(0).tolist())
             for k,(y,z) in targets.items()}
    if job["kind"]=="labels":
        file=dest/"pulses.npz"
        np.savez_compressed(file,x=x.numpy(),**{f"y{k}":y.numpy() for k,(y,_) in targets.items()},
                            **{f"d{k}":diff.numpy() for k,(_,diff) in targets.items()})
        return dict(eligible=True,file=sha(file),diagnostics=diagnostics,summary=summary)
    check(job["seed"] not in TRAIN,"train/test leakage")
    env.restore(start)
    again=lane.batch(env.rollout(net,noise,high))
    check(all(t.equal(ref[k],again[k]) for k in ref),"counterfactual changed the high rollout")
    probe=ref["x"][::4].clone()
    reference=[prior.effects(net,initial,lane,ref,o,probe) for o in orders]
    table={}
    for k,how in low.items():
        file=root/"receipts"/f"fit-{job['age']}-{k}.json"
        fit_record=read(file)
        check(fit_record["train"]==list(TRAIN) and fit_record["job"]["code"]==k,"model selection")
        model={name:t.tensor(val,dtype=t.float64) for name,val in fit_record["model"].items()}
        local=capture(x,*targets[k],model,random)
        methods={}
        for mode in MODES:
            b,note=mixed(lane,env,start,net,noise,high,how,random,features,job["age"],mode,model)
            outcomes=[prior.delta(a,prior.effects(net,initial,lane,b,o,probe),origin)
                      for a,o in zip(reference,orders,strict=True)]
            methods[mode]=dict(**note,orders=outcomes,fall=int(b["fall"].sum()),
                               swap_flips=int((ref["swap"]!=b["swap"]).sum()),
                               advantage_rms=float((ref["adv"]-b["adv"]).square().mean().sqrt()))
            print(job["seed"],k,mode,note["substeps"],flush=True)
        table[k]=dict(capture=local,methods=methods,fit=sha(file))
    return dict(eligible=True,diagnostics=diagnostics,summary=summary,table=table,
                scope="Native single-action calibration then actual 32-action rollouts. No E12 credit.")
