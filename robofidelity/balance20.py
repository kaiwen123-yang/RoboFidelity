"""Go2 fixed-quota comparisons. No changes to the historical policy or solver."""
from __future__ import annotations

# Twelve distinct tolerance rules, a cap ablation, full reference and four time-step arms.
PRIMARY=("N_q50","N_event","N_full","N_adapt","N_random","high")
GRID=("N_q50","N_event","L_q50","N_guard","N_q25","L_random","N_full","N_random",
      "N_phys","N_cap","L_full","N_adapt","N_td","N_q75","N_tail","L_event","N_none","high")
RATIOS={"q25":1,"q50":2,"q75":3,"full":4,"none":2,"cap":2,"phys":2,"tail":2}
LEGACY={"high","N_random","N_event","N_td","N_guard","L_random","L_event"}
STEPS=(128,256,384,448)
BASE=952001
WHOLE=tuple(i for i in range(39) if i!=22)  # exclude the knee-specific movement channel
PHYS=(9,11,12,13,16,17,18,19,26,27,28,29,30,31,32,33)
EXTRA=("candidate_fraction","protected","directed","uniform","ordinary_touched",
       "remaining_mean","risk_mean","candidate_miss","risk_spread","body_tilt",
       "left_right_force","front_back_force","joint_rate","turn_error","swap_candidates")


def schedule():
    result={}
    for b,arms in enumerate((GRID,GRID[::-1],PRIMARY[3:]+PRIMARY[:3],(PRIMARY[3:]+PRIMARY[:3])[::-1])):
        for arm in arms:
            result[f"b{b+1:02d}-{arm}"]=dict(arm=arm,cohort=b,seeds=list(range(BASE+8*b,BASE+8*b+8)))
    return result


def ranks(score):
    import torch as t
    # Stable ascending world ID in a tie. Assignment is entirely lane-private.
    order=t.argsort(score,dim=1,descending=True,stable=True)
    index=t.arange(score.shape[1],device=score.device).expand_as(order)
    return t.empty_like(order).scatter_(1,order,index)


def allocate(event,risk,jitter,rule,adaptive=None,budget=128):
    """Reserve event seats, then take a fraction of remaining seats by risk.

    The random subset is uniform without replacement among worlds not already
    selected. The exact same pre-drawn jitter orders tied events in all arms.
    """
    import torch as t
    if rule not in RATIOS and rule!="adapt":raise ValueError(rule)
    if not (event.shape==risk.shape==jitter.shape and event.ndim==2 and 0<budget<=event.shape[1]):
        raise ValueError("budget or shapes")
    limit=0 if rule=="none" else budget//2 if rule=="cap" else budget
    eligible=event>0
    # Keep event ranking identical to the registered event baseline.
    core=(ranks(event+jitter*.001)<limit)&eligible
    free=budget-core.sum(1,keepdim=True)
    fraction=adaptive if rule=="adapt" else RATIOS[rule]
    count=free*fraction//4
    directed=ranks(risk.masked_fill(core,-t.inf))<count
    left=free-count
    random=ranks(jitter.masked_fill(core|directed,-t.inf))<left
    return core,directed,random


def tensors(model,device):
    import torch as t
    return {k:t.tensor(v,device=device,dtype=t.float32 if k!="used" else t.long)
            for k,v in model.items() if k in ("used","mean","sd","weight","bias","beta")}


def predict(features,model):
    import torch as t
    x=features.index_select(1,model["used"])
    z=((x-model["mean"])/model["sd"]).clamp(-5,5)
    hidden=t.tanh(z@model["weight"]+model["bias"])
    # Centering within a lane adds the same offset to all its scores.
    return t.cat([z,hidden],1)@model["beta"]
