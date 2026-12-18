"""Causal scoring from pre-solve inputs only. Full four-of-sixteen enumeration."""
from __future__ import annotations
import itertools
import torch as t
from tools import rf_world_rank as rank
from tools.rf_world_state import N,check
from tools.rf_gain_labels import K,mask

POINT=("first","mean","stable","physics")
JOINT=("additive","joint","guard")
RULES=POINT+JOINT
COMBOS=t.tensor(list(itertools.combinations(range(N),K)),dtype=t.long)
SETS=t.zeros(len(COMBOS),N,dtype=t.double).scatter_(1,COMBOS,1.)
I,J=t.triu_indices(N,N,1)
PAIRS=SETS[:,I]*SETS[:,J]
DECAY=.75


def standard(x):
    return ((x-x.mean(1,keepdim=True))/x.std(1,keepdim=True).clamp_min(1.e-8)).clamp(-3,3)


@t.no_grad()
def inputs(before,nets,previous,axis):
    check(set(before)==set(rank.ALLOWED),"solver information in selector")
    x,names,heur,energy=rank.features(before,nets)
    prior=rank.predict(before,nets,previous,axis)
    v=before["v"]
    q=before["q"]
    kin=before["kin"]
    obs=before["obs"]
    raw=before["raw"]
    # Value sensitivity at the current observation, evaluated analytically with existing weights.
    critic=nets[1]
    h=critic[0](obs)
    l=critic[2](critic[1](h))
    slope=(l.clamp_max(0).exp()*critic[4].weight)@critic[2].weight
    grad=(slope*h.clamp_max(0).exp())@critic[0].weight
    impact=kin[...,0]+.02*kin[...,1]
    extras=t.stack([grad[...,:12].norm(dim=-1),grad[...,12:24].norm(dim=-1),
         grad[...,24:28].norm(dim=-1),critic(obs).squeeze(-1),q[...,4:6].square().sum(-1),
         v[:,:,2],impact.abs().amin(-1),kin[...,0].std(-1),kin[...,1].std(-1),
         (impact<0).sum(-1),raw.std(-1),prior["td"],prior["energy"]],-1)
    combined=t.cat((x,extras.double()),-1)
    # All transforms below are per decision. Never center over time or the test dataset.
    point=standard(combined)
    noise=((raw-before["mu"])/nets[3].exp()).double()
    direction=noise/noise.norm(dim=-1,keepdim=True).clamp_min(1.e-8)
    latent=t.cat([point[...,[0,1,2,3,9,15,17,22,26,29,30,31,40]],
                  direction*(1+.25*point[...,40:41])],-1)
    check(bool(t.isfinite(combined).all()),"bad input")
    return combined,point,latent,prior


def set_parts(point,latent,masks):
    """Sum of within-tick means, pair products and interactions with earlier selections."""
    w=masks.double()
    a=t.einsum("bti,tif->btf",w,point)/K
    b=t.einsum("bti,tif->btf",w,latent)
    square=t.einsum("bti,tif->btf",w,latent.square())
    pair=(b.square()-square)/(K*(K-1))
    means=b/K
    history=t.zeros_like(means[:,0])
    carry=t.zeros_like(history)
    for j in range(32):
        carry+=history*means[:,j]
        history=DECAY*history+(1-DECAY)*means[:,j]
    return t.cat([a.mean(1),pair.mean(1),carry/32],-1)


def all_scores(point,latent,history,beta):
    """Exactly 1,820 candidates at this tick. No later inputs are used."""
    width=point.shape[-1]
    dim=latent.shape[-1]
    linear=point@beta[:width]/K
    if len(beta)==width:return SETS@linear
    linear+=latent@(history[:,None]*beta[width+dim:])/K
    pairs=((latent[I]*latent[J])@beta[width:width+dim])/(K*(K-1)/2)
    return SETS@linear+PAIRS@pairs


def select(point,latent,beta,history=None,alternative=None):
    if history is None:history=t.zeros(latent.shape[-1],dtype=t.double)
    gains=all_scores(point,latent,history,beta)
    win=int(gains[:,0].argmax())
    chosen=SETS[win].bool()
    fallback=False
    if alternative is not None:
        # Require a positive predicted contrast against the simple rule for every leave-one-seed-out fit.
        idx=t.where((SETS[:,t.where(alternative)[0]].sum(1)==K))[0]
        check(len(idx)==1,"fallback")
        if not bool(((gains[win]-gains[int(idx.item())])>1.e-12).all()):
            chosen=alternative
            fallback=True
    history=history*DECAY+(1-DECAY)*latent[chosen].mean(0)
    return chosen,history,fallback


def tensors(d):
    return {k:t.tensor(x,dtype=t.double) for k,x in d.items()}


def decode(model,axis):
    d=model["fit"][axis]
    return {**tensors(d["linear"]),"net":tensors(d["net"]),"q":tensors(d["q"])}


def physical(x,weights,possible):
    m=weights["net"]
    v=t.tanh(x@m["a"]+m["b"])
    v=t.tanh(v@m["c"]+m["d"])
    out=v@m["e"]+m["f"]
    # Bounded conditional estimates on the original TD-squared scale plus expected event correction.
    continuous=m["level"]*(t.exp(out[...,:2].clamp(0.,10.))-1.)
    event=t.softmax(out[...,2:],-1)
    return continuous[...,0]-continuous[...,1]+possible*2.56*(event[...,1]-event[...,2])


def point_scores(data,weights):
    combined,point,latent,prior=data
    x=((combined-weights["mean_x"])/weights["sd_x"]).clamp(-5,5)
    phi=t.cat([x,x.square(),x*x[...,:1],x*x[...,3:4],x*x[...,26:27]],-1)
    scores={k:phi@weights[k] for k in ("first","mean","stable")}
    scores["physics"]=physical(x,weights,combined[...,0])
    return scores


def fallback_for(prior,axis):
    return mask(prior["event" if axis=="N" else "td"])


@t.no_grad()
def choose(data,weights,axis):
    _,point,latent,prior=data
    scores=point_scores(data,weights)
    masks={k:mask(v) for k,v in {**prior,**scores}.items()}
    guarded=fallback_for(prior,axis)
    fallbacks=0
    for name in JOINT:
        betas=weights["q"][name]
        result=[]
        history=None
        for i in range(32):
            choice,history,back=select(point[i],latent[i],betas,history,
                                        guarded[i] if name=="guard" else None)
            result.append(choice);fallbacks+=int(back)
        masks[name]=t.stack(result)
    return masks,scores,fallbacks
