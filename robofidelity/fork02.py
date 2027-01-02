"""Crossed simulation futures and optimizer permutations. No learning rule uses a future observation."""
from __future__ import annotations

from tools.rf_pool import check
from robofidelity import credit02

NAMES=("bin0","bin1","bin2","bin3","random","all_high","all_low")
EXTREMES=("all_high","all_low")
BLOCKS=4
TICKS=8


def quota_masks(signal,robot,seed,age):
    """Only first-period assignments differ. The rest of this update follows a common random schedule."""
    import numpy as np
    check(len(signal)==16 and robot in ("g1","panda"),"native choice")
    bins=credit02.quantiles(signal)
    plan=np.zeros((7,4,16),dtype=bool)
    for tick in range(4):
        key=credit02.key("choice02","positions",robot,seed,age,tick)
        ids=np.random.default_rng(key).permutation(16)
        plan[:,tick,ids[:4]]=True
    plan[:4,0]=np.arange(4)[:,None]==bins
    plan[5,0]=True
    plan[6,0]=False
    check((plan[:5].sum(2)==4).all() and (plan[:4,0].sum(0)==1).all(),"balanced action sets")
    return plan


def combine(lib,rows,masks):
    """Rebuild two potential per-world packets and check every field against five actual rollouts."""
    t=lib.t
    check(len(rows)==5 and masks.shape==(7,4,16) and (masks[:,1:]==masks[:1,1:]).all(),
          "identical remaining assignments")
    check(all(len(x)==32 and all(len(y)==8 for y in x) for x in rows),"raw PPO window")
    packets=[list(map(t.stack,zip(*branch,strict=True))) for branch in rows]
    bins=t.as_tensor(masks[:4,0].astype("int64")).argmax(0)
    hi,lo=[],[]
    for p,group in enumerate(zip(*packets,strict=True)):
        x=t.stack(group)
        check(tuple(x.shape[1:3])==(32,16) and x.ndim in (3,4),"private tensor")
        if p<4:
            check(t.equal(x[:,0],x[:1,0].expand_as(x[:,0])),"unmatched current action or observation")
        def select(ix):
            data=x.permute(0,2,1,*range(3,x.ndim))
            return data[ix,t.arange(16)].transpose(0,1).contiguous()
        a,b=select(bins),select((bins+1)%4)
        check(all(t.equal(t.where(t.as_tensor(mask).reshape(1,16,*([1]*(a.ndim-2))),a,b),x[i])
                  for i,mask in enumerate(masks[:5,0])),"world coupling or random stream drift")
        hi.append(a)
        lo.append(b)
    def materialize(packet):
        return [list(row) for row in zip(*(item.unbind() for item in packet),strict=True)]
    return materialize(hi),materialize(lo)


def decompose(scores):
    """Per-parent unbiased moment components for a four-arm choice, conditional on the fixed panels."""
    import numpy as np
    y=np.asarray(scores,dtype=np.float64)
    check(y.shape==(2,2,4) and np.isfinite(y).all(),"2 futures x 2 orders x 4 lists")
    d=y-y.mean(axis=2,keepdims=True)
    def common(df,do):
        return float((d*np.roll(d,(df,do),axis=(0,1))).mean())
    total=common(0,0)
    future=common(0,1)
    order=common(1,0)
    signal=common(1,1)
    return dict(total=total,repeatable=signal,action_noise=future-signal,shuffle=order-signal,
                interaction=total-future-order+signal)


def transfer(scores,metric=None):
    """Gain over a uniform draw from these four arms. Split credit equally for all ties."""
    import numpy as np
    s=np.asarray(scores,dtype=np.float64)
    z=s if metric is None else np.asarray(metric,dtype=np.float64)
    check(s.shape==z.shape==(2,2,4) and np.isfinite(s).all() and np.isfinite(z).all(),"crossed outcomes")
    d=z-z.mean(-1,keepdims=True)
    best=s==s.max(-1,keepdims=True)
    w=best/best.sum(-1,keepdims=True)
    def score(df,do):
        return float((w*np.roll(d,(df,do),axis=(0,1))).sum(-1).mean())
    return dict(same=score(0,0),new_order=score(0,1),new_noise=score(1,0),both_new=score(1,1),
                tied=float((best.sum(-1)>1).mean()))


def cross_panels(success):
    """Use each fixed panel once as a selector and the other as a separate test."""
    import numpy as np
    y=np.asarray(success,dtype=np.float64)
    check(y.shape==(2,2,4,2) and np.isfinite(y).all(),"two independent development panels")
    scores=[transfer(y[...,p],y[...,1-p]) for p in range(2)]
    return {name:.5*(scores[0][name]+scores[1][name]) for name in scores[0]}


def analyse(x):
    """One independent parent contribution. Technical repeats never inflate the sample count."""
    import numpy as np
    outcomes=x["outcomes"]
    check(len(outcomes)==4 and {(q["future"],q["order"]) for q in outcomes}==
          {(0,0),(0,1),(1,0),(1,1)},"balanced two-way design")
    data=sorted(outcomes,key=lambda r:(r["future"],r["order"]))
    def values(name):
        return [r["choices"][a][name] for r in data for a in NAMES]
    def metric(name):
        return np.array(values(name),dtype=np.float64).reshape(2,2,7)
    trials=x["cases"]
    check(trials>0 and all(set(r["choices"])==set(NAMES) for r in data),"case coverage")
    success=metric("success")*100./trials
    risk=metric("unsafe")*100./trials
    reward=metric("reward")
    delta=metric("actor_error")
    check((delta[:,:,5]==0).all() and (delta>=0).all(),"actor comparison against high prefix")
    check(np.isfinite([success,risk,reward,delta]).all(),"scores")
    # Extra negative controls and dosage anchors are deliberately outside the four-way bound.
    s=success[:,:,:4]
    r=risk[:,:,:4]
    z=reward[:,:,:4]
    nearest=-delta[:,:,:4]
    which=x["predicted_bin"]
    check(type(which) is int and 0<=which<4,"lagged predictor")
    def relative(y,i):
        return float((y[:,:,i]-y[:,:,4]).mean())
    check(all(0<=v<=trials for field in ("success","unsafe") for v in values(field)),
          "count out of range")
    panel_scores=[]
    panels=set()
    for q in data:
        for name in NAMES:
            row=q["choices"][name]
            counts=[v["result"] for v in row["raw"]]
            check(len(counts)==2 and all(v["trials"]==48 for v in counts) and trials==96 and
                  all(sum(v[field] for v in counts)==row[field] for field in ("success","unsafe")),
                  "raw score and episode count")
            panels.add(tuple(v["scenario"] for v in counts))
            if name in NAMES[:4]:
                panel_scores.append([v["success"]*100./48 for v in counts])
    check(len(panels)==1 and len(set(next(iter(panels))))==2,"panel alignment")
    return dict(components={k:decompose(t) for k,t in (("success",s),("risk",r),("reward",z))},
        benefit={label:dict(success=relative(success,i),risk=relative(risk,i),reward=relative(reward,i))
                 for label,i in (("signed_bin",which),("physical",0),("opposite",3),("high",5),("low",6))},
        repeat=dict(success=transfer(s),cross_panel_success=cross_panels(np.reshape(panel_scores,(2,2,4,2))),
                    risk_at_success=transfer(s,r),
                    reward_to_success=transfer(z,s),actor_to_success=transfer(nearest,s),
                    reward=transfer(z),security=transfer(-r)),
        means={a:dict(success=float(success[:,:,i].mean()),risk=float(risk[:,:,i].mean()),
                      reward=float(reward[:,:,i].mean()),actor_error=float(delta[:,:,i].mean()))
               for i,a in enumerate(NAMES)})
