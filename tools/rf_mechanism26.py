"""Why can a gate catch every local event and still fail after PPO? CPU matched mechanisms."""
from __future__ import annotations

import hashlib
import math
from types import SimpleNamespace
from unittest.mock import patch
from tools.rf_pool import check,read,sha
from tools import rf_value26 as study,rf_pulse26 as pulse
from robofidelity import value26

PULSE="c0b8e98d4c36e64f7b53be7ac90c87f1f4ef36c135cb5d0427c68c793f659495"
GROUPS=(("x","a","lp","done"),("adv","value"),("label",))
ORDERS=3


def jobs(root):
    src=root.parent/"pulse26"
    check(sha(src/"plan.json")==PULSE==read(src/"lanes-complete.json")["plan"],"pulse terminal")
    d={}
    for age in pulse.AGES:
        for s in pulse.TEST:
            key=f"holdout-{age}-{s}"
            path=src/"receipts"/(key+".json")
            ref=read(path)
            check(ref["eligible"] and ref["plan"]==PULSE,"pair")
            for code in ((4,10) if s%2 else (10,4)):
                d[f"m-{age}-{s}-{code}"]=dict(kind="effects",cpu=True,python="py40",age=age,seed=s,dt=code/10,
                      parent=ref["job"]["parent"],prior=key,receipt=sha(path))
    return d


def shapley(errors):
    """Mean marginal removal of squared error across all six orders of the three substitutions."""
    check(set(errors)==set(range(8)),"full factorial")
    shares=[]
    for j in range(3):
        value=0.
        for mask in range(8):
            if mask&(1<<j):
                continue
            n=mask.bit_count()
            w=math.factorial(n)*math.factorial(2-n)/6
            value+=w*(errors[mask]-errors[mask|(1<<j)])
        shares.append(value)
    check(math.isclose(sum(shares),errors[0]-errors[7],rel_tol=1e-8,abs_tol=1e-12),"conservation")
    return shares


def substitute(a,b,mask):
    result=dict(a)
    for i,keys in enumerate(GROUPS):
        if mask&(1<<i):
            for k in keys:
                result[k]=b[k]
    return result


def swap_credit(lane,b,h):
    """Keep all low-branch inputs, termination and bootstrap targets. Only replace the event reward."""
    t=lane.t
    r=b["r"]+1.6*(h["swap"]-b["swap"])*(~b["term"])
    x=dict(b,r=r)
    rows=list(zip(*[x[k].reshape(32,512,*x[k].shape[1:]) for k in lane.NAMES],strict=True))
    return lane.batch(rows)


def variable(lane,env,start,net,noise,hi,lo,random,quota=None):
    t=lane.t
    from p03.e11_signal import TH
    plant=env.p
    env.restore(start)
    plant.count[:]=0
    base=plant.act
    masks=[]
    def decide(how,ctrl,down):
        j=len(masks)
        if quota is None:
            z=env.hist.hist
            pairs=t.minimum(z[:,:,[0,1]],z[:,:,[3,2]]).amin(0)
            opposite=env.hist.last[:,None]==t.tensor([-1,1])
            walking=lane.command(env.plan,env.clock)[:,0]!=0
            take=(((pairs>=TH)&opposite).any(1)&walking)|((~walking)&(env.shape.held>=91))
        else:
            take=t.zeros(512,dtype=t.bool)
            take[t.argsort(random[j],descending=True,stable=True)[:quota[j]]]=True
        masks.append(take)
        if take.any():
            base(hi,ctrl,down,take.numpy())
        if not take.all():
            return base(lo,ctrl,down,(~take).numpy())
        return t.tensor(plant.q,dtype=t.float32),t.tensor(plant.v,dtype=t.float32)
    with patch.object(plant,"act",decide):
        b=lane.batch(env.rollout(net,noise,hi))
    m=t.stack(masks)
    k=m.sum(1).tolist()
    expected=10*(10*sum(k)+lo[1]*(32*512-sum(k)))
    check(expected==int(plant.count[1]) and not plant.warnings(),"variable work")
    return b,dict(k=k,substeps=expected,newton=int(plant.count[0]),mask=hashlib.sha256(m.numpy().tobytes()).hexdigest())


def measure(root,folder,job):
    path=root.parent/"pulse26/receipts"/(job["prior"]+".json")
    check(sha(path)==job["receipt"],"previous measurement")
    prior=read(path)["table"][str(round(job["dt"]*10))]
    with patch.object(study,"parent",pulse.folder):
        lane,net,env,noise,perms,random,hi,lo=study.inputs(root,job,root.parent/"next22/lib")
    t=lane.t
    base=net.vector()
    start=env.snapshot()
    x0=net.keep()
    h,_,_=study.fork(env,net,lane,start,noise,random,hi,lo,job,"high")
    probe=h["x"][::4].clone()
    refs=[study.effects(net,x0,lane,h,o,probe) for o in perms]
    table={}
    quota=None
    for method in ("event","random","necessary","matched"):
        if method in ("event","random"):
            b,info,_=study.fork(env,net,lane,start,noise,random,hi,lo,job,method)
            check(prior["methods"][method]["mask"]==info["mask"],"reproduction of request sequence")
        else:
            b,info=variable(lane,env,start,net,noise,hi,lo,random,quota)
            if method=="necessary":
                quota=info["k"]
            else:
                check(info["k"]==quota,"count replay")
        x=(h["swap"]!=b["swap"]).view(32,512)
        step=x.sum(1).tolist()
        errors=[]
        for j,(o,ref) in enumerate(zip(perms,refs,strict=True)):
            def effect(batch):
                z=study.effects(net,x0,lane,batch,o,probe)
                return study.delta(ref,z,base)["actor_sse"]
            d={0:effect(b)}
            if method in ("random","event"):
                want=prior["methods"][method]["orders"][j]["actor_sse"]
                check(d[0]==want,"update drift")
            if method in ("event","necessary"):
                for m in range(1,8):
                    d[m]=effect(substitute(b,h,m))
                check(d[7]==0,"all input substitution must recover target")
                share=shapley(d)
            else:
                share=None
            errors.append(dict(sse=d[0],factorial=d,shares=share,
                               only_event_reward=effect(swap_credit(lane,b,h))))
        table[method]=dict(info=info,orders=errors,exchange_flips=step,
            term_changed=int((b["term"]!=h["term"]).sum()),first_change=next((i+1 for i,n in enumerate(step) if n),None),
            advantage_rms=float((b["adv"]-h["adv"]).square().mean().sqrt()))
        print(job["seed"],method,sum(step),info["substeps"],flush=True)
    return dict(eligible=True,table=table,groups=GROUPS,
                scope="Real trajectories for the four policies. Post-hoc training-data substitutions are diagnostic only.")
