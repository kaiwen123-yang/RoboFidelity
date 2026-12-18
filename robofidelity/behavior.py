"""Pre-decision, lane-private features shared by CPU calibration and GPU scheduling."""
from __future__ import annotations
import math

WORLD=512
HIGH=128
AXES=("N","L")
RULES=("random","event","td","outcome","guard")
ENDPOINTS=("high","loose","coarse")
ARMS=ENDPOINTS+tuple(a+"_"+r for a in AXES for r in RULES)
TARGETS=("progress","stop","restart","stability","contact","td","value","adv","clip","action")


def mode(arm):
    if arm in ENDPOINTS:return dict(high="H",loose="N",coarse="L")[arm]
    return {"N":"tolerance","L":"split"}[arm.split("_")[0]]


def substeps(arm,updates=1):
    per_step=(50 if arm=="coarse" else 62.5 if arm.startswith("L_") else 100)
    return int(per_step*WORLD*32*updates)


def features(q,v,hist,sg,held,cmd,x,raw,mu,std):
    """One row per independent world. No next command, outcome, evaluator or population features."""
    import torch as t
    from robofidelity.six import event_inputs,TH
    stopped=cmd[:,0]==0
    prev=hist[:,-1];minimum=hist.amin(1)
    sw,lock,unload=event_inputs(minimum,prev,sg,stopped,held)
    speed=v[:,:2].norm(dim=1)
    up=1.-2*(q[:,4].square()+q[:,5].square())
    action=raw.tanh()
    exposure=((1.-mu.tanh().square())*std).square().mean(1).sqrt()
    prior=x[:,28:40]
    turn=cmd[:,1].abs()
    knee=(action-prior).abs()[:,2::3]
    change=(prev-hist[:,0]).abs()
    f=t.stack([sw,lock,unload,stopped,sg!=0,held.float()/101.,cmd[:,0],turn,cmd[:,2],
       speed,(speed-cmd[:,0]).abs(),v[:,2],v[:,3:5].norm(dim=1),v[:,5],x[:,27],
       (v[:,5]-cmd[:,1]).abs(),q[:,2],up,v[:,6:].norm(dim=1),v[:,6:].abs().amax(1),
       action.abs().mean(1),(action-prior).norm(dim=1),knee.amax(1),exposure,
       ((raw-mu)/std.clamp_min(1.e-6)).norm(dim=1),mu.abs().mean(1),
       prev.amax(1),prev.sum(1),(prev-TH).abs().amin(1),(prev-1.).abs().amin(1),
       (minimum-TH).abs().amin(1),(prev>=TH).float().sum(1),change.amax(1),
       (prev[:,0]+prev[:,1]-prev[:,2]-prev[:,3]).abs(),
       (prev[:,0]+prev[:,2]-prev[:,1]-prev[:,3]).abs(),
       v[:,6:9].norm(dim=1),v[:,9:12].norm(dim=1),x[:,42],x[:,43]],-1)
    return f.float()


def parameters(model,device):
    import torch as t
    return {k:t.tensor(v,dtype=t.float32,device=device) for k,v in model.items()
            if k in ("mu","sd","w1","b1","w2","b2","w3","b3","unit","center","spread")}


def infer(x,par):
    import torch as t
    a=((x-par["mu"])/par["sd"]).clamp(-5,5)
    h=t.tanh(a@par["w1"]+par["b1"])
    h=t.tanh(h@par["w2"]+par["b2"])
    y=(h@par["w3"]+par["b3"]).reshape(-1,2,len(TARGETS)).clamp(0.,8.)
    diff=y[:,0]-y[:,1]
    s=((diff-par["center"])/par["spread"]).clamp(-4,4)
    event=x[:,0]*2+x[:,1]
    # The public cue and the present stopped flag are the only phase gates.
    restart=x[:,8];stop=x[:,3]
    task=.25*s[:,0]+.25*s[:,3]+.15*s[:,4]+.35*(s[:,1]*stop+
          (s[:,2]*restart+s[:,0]*(1-restart))*(1-stop))
    learn=.40*s[:,6]+.25*s[:,7]+.20*s[:,8]+.15*s[:,9]
    return y,task,learn,event,s[:,5]


def priority(rule,task,learn,event,td,scale,jitter):
    """All tensors [lanes,512]. scale uses the previous completed PPO block only."""
    import torch as t
    if rule=="random":return jitter
    if rule=="event":return event+jitter*.001
    if rule=="td":return td+jitter*1.e-5
    if rule=="outcome":return task+jitter*1.e-5
    if rule=="guard":
        risk=(scale+.15).reciprocal().clamp(.15,2.)
        score=task+risk*learn
        # Keep the simple event/TD fallback for weak or contradictory recommendations.
        use=(task>.20)&(learn>0)&(score>.5)
        return 32.*event+t.where(use,4.+score,td*.25)+jitter*1.e-5
    raise ValueError(rule)
