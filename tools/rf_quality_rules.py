"""Pre-solve predictors for contact, state value, action and PPO boundaries."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import os
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_quality_targets as tg, rf_gain_rules as base, rf_gain_labels as lab
from tools import rf_world_rank as rank
from tools.rf_world_state import check,load,digest,save,key,DEV,TEST

HEADS=("force","motion","value","action","adv","sign","clip","td")
FIXED=("random","event","td","physics","value","action","boundary","blend","guard")
DYNAMIC=("reserve","matched")
METHODS=FIXED+DYNAMIC
K=4
WEIGHTS=(0.,.05,.20,.20,.20,.15,.15,.05)


def inputs(root,axis):
    """No validation labels or control outcomes are permitted in this fit."""
    which=load(root/"targets.json")
    check(not which["failed"] and which["source"]==digest(tg.__file__),"target provenance")
    X=[];Y=[]
    for s,u,p in tg.cases():
        if s not in DEV:continue
        name=key(s,u,p)
        f=root/"targets"/(name+".npz")
        rec=load(f.with_suffix(".json"))
        check(rec["seed"]==s and rec["orders"]==list(tg.ORDERS) and digest(f)==rec["raw"] and
              digest(f.with_suffix(".json"))==which["records"][name] and rec["signals"]==list(tg.SIGNALS),"labels")
        with np.load(f,allow_pickle=False) as z:
            X.append(z[axis+"_x"]);Y.append(z[axis+"_y"])
    return t.from_numpy(np.concatenate(X)).flatten(0,1),t.from_numpy(np.concatenate(Y)).flatten(0,1)


def gains(raw,models):
    x=((raw-models["mu"])/models["sd"]).clamp(-5,5).float()
    layers=models["weights"]
    shape=x.shape[:-1]
    x=x.reshape(-1,x.shape[-1])
    h=t.tanh(x@layers[0]+layers[1])
    h=t.tanh(t.bmm(h,layers[2])+layers[3])
    y=t.bmm(h,layers[4])+layers[5]
    y=y.reshape(len(layers[0]),*shape,2,len(HEADS)).clamp(0,9)
    return y[...,0,:]-y[...,1,:],y[...,0,:]


def ensemble(raw,models):
    advantage,residual=gains(raw,models)
    norm=(advantage-models["center"])/models["spread"]
    weight=t.tensor(WEIGHTS)
    risk=norm.clamp(-4.,4.)@weight
    # Previous support, uninterrupted stop duration and public command only.
    priority=2.*raw[...,0].float()+raw[...,1].float()
    weighted=risk+2.5*priority
    return weighted,advantage.mean(0),residual.mean(0),priority


def decode(model,axis):
    x=model["models"][axis]
    return dict(mu=t.tensor(x["mu"],dtype=t.double),sd=t.tensor(x["sd"],dtype=t.double),
        weights=[t.tensor(layer,dtype=t.float32) for layer in x["weights"]],
        center=t.tensor(x["center"]),spread=t.tensor(x["spread"]),cut=x["cut"])


def fit_axis(root,axis):
    x,y=inputs(root,axis)
    mu=x.mean(0);sd=x.std(0).clamp_min(1.e-8)
    v=((x-mu)/sd).clamp(-5,5).float()
    targets=y[...,[tg.SIGNALS.index(k) for k in HEADS]]
    level=targets.mean((0,1)).clamp_min(1.e-8)
    label=t.log1p(targets/level).flatten(1,2).float()
    params=[]
    # Cluster leave-one-policy-out ensemble. Only development seeds determine calibration.
    for holdout in range(4):
        t.manual_seed(81129+holdout+(axis=="N")*100)
        valid=t.where(t.arange(len(x))//20480!=holdout)[0]
        check(len(x)==81920 and len(valid)==61440,"seed exclusion")
        net=t.nn.Sequential(t.nn.Linear(x.shape[1],64),t.nn.Tanh(),t.nn.Linear(64,40),
                            t.nn.Tanh(),t.nn.Linear(40,label.shape[-1]))
        opt=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.005)
        for _ in range(18):
            for ix in valid[t.randperm(len(valid))].split(1024):
                error=(net(v[ix])-label[ix]).square().mean()
                opt.zero_grad(set_to_none=True)
                error.backward()
                t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
                opt.step()
        params.append([a.detach().T if a.ndim==2 else a.detach()[None] for a in net.parameters()])
    layers=[t.stack(list(a)) for a in zip(*params)]
    data=dict(mu=mu,sd=sd,weights=layers)
    g,_=gains(x,data)
    data.update(center=g.mean((0,1)),spread=g.std((0,1)).clamp_min(.01))
    votes,*_=ensemble(x,data)
    conf=votes.mean(0)-votes.std(0)
    check(t.isfinite(conf).all(),"training")
    return dict(mu=mu.tolist(),sd=sd.tolist(),level=level.tolist(),weights=[a.tolist() for a in layers],
                center=data["center"].tolist(),spread=data["spread"].tolist(),
                cut=float(t.quantile(conf,.75)),dev=len(x))


def freeze(root):
    lab.st.bind()
    started=time.monotonic()
    result={}
    for axis in lab.AXES:
        result[axis]=fit_axis(root,axis)
        print("trained",axis,result[axis]["cut"],flush=True)
    save(root/"models/quality.json",dict(schema="rf.quality.model.v1",source=digest(__file__),
        target=digest(tg.__file__),design=digest(root/"design.json"),dev=list(DEV),held=list(TEST),
        heads=HEADS,weights=WEIGHTS,models=result,seconds=time.monotonic()-started))


def models(root,axis):
    model=load(root/"models/quality.json")
    check(model["source"]==digest(__file__) and model["design"]==digest(root/"design.json") and
          model["target"]==digest(tg.__file__) and model["dev"]==list(DEV),"model identity")
    other=load(root.parent/"gain18/models/gain.json")
    check(other["rules"]==digest(base.__file__) and other["dev"]==list(DEV),"previous model")
    return decode(model,axis),base.decode(other,axis),rank.validate_model(root.parent/"worlds18")


def top(scores,n):
    check(0<=n<=16 and bool(t.isfinite(scores).all()),"selection input")
    out=t.zeros(16,dtype=t.bool)
    out[t.argsort(scores,descending=True,stable=True)[:n]]=True
    return out


class Bank:
    """Online budget. Up to eight per tick, at most sixteen credits carried in either direction."""
    def __init__(self):
        self.remaining=128
        self.i=0
        self.forced=0
        self.holds=0

    def quota(self,wanted):
        check(0<=self.i<32 and 0<=wanted<=16,"quota clock")
        later=31-self.i
        minimum=max(0,self.remaining-min(8*later,4*later+16))
        maximum=min(8,self.remaining-max(0,4*later-16))
        check(0<=minimum<=maximum<=8,"quota range")
        picked=max(minimum,min(maximum,wanted))
        self.forced+=max(0,picked-wanted)
        self.holds+=max(0,4-picked)
        self.remaining-=picked
        self.i+=1
        check(self.i!=32 or self.remaining==0,"unused credit")
        return picked


def decisions(raw,old,params):
    v,g,risks,priority=ensemble(raw,params[0])
    boundary=(g[...,5]/params[0]["spread"][5]+g[...,6]/params[0]["spread"][6])*.5
    return dict(value=g[...,2],action=g[...,3],boundary=boundary,blend=v.mean(0),
                physics=base.physical(((raw-params[1]["mean_x"])/params[1]["sd_x"]).clamp(-5,5),
                                      params[1],raw[...,0]),event=old["event"],td=old["td"],
                conf=v.mean(0)-v.std(0),votes=v,priority=priority,risks=risks)


def guard(peak,td,votes):
    # Prefer event-eligible rows and fill by predicted TD. Replace at most one non-critical seat.
    chosen=top(peak.double()*50.+td.clamp(-10,10),4)
    free=t.where(chosen&(peak==0))[0]
    if len(free)==0:return chosen,False
    add=t.where(~chosen)[0]
    scores=votes[:,add,None]-votes[:,None,free]
    worst=scores.amin(0)
    i=int(worst.argmax())
    a,b=divmod(i,len(free))
    if float(worst[a,b])>.10:
        chosen[add[a]]=True;chosen[free[b]]=False
        return chosen,True
    return chosen,False


def choose_one(rule,scores,j,bank,cut,rnd,profile=None):
    if rule=="random":return top(rnd,4)
    if rule=="guard":return guard(scores["priority"][j],scores["td"][j],scores["votes"][:,j])[0]
    if rule in DYNAMIC:
        conf=scores["conf"][j]
        k=bank.quota(int((conf>cut).sum())) if profile is None else profile[j]
        return top(conf if rule=="reserve" else rnd,k)
    return top(scores[rule][j],4)


@t.no_grad()
def allocate(z,nets,axis,params,seed):
    x,_,_,old=base.inputs(rank.prior(z),nets,params[2],axis)
    v=decisions(x,old,params)
    draws=t.rand(32,16,generator=t.Generator().manual_seed(seed))
    masks={}
    for rule in METHODS:
        bank=Bank()
        masks[rule]=t.stack([choose_one(rule,v,j,bank,params[0]["cut"],draws[j]) for j in range(32)])
        check(int(masks[rule].sum())==128,"quota")
        if rule=="reserve":forced=bank.forced
    check(t.equal(masks["matched"].sum(1),masks["reserve"].sum(1)),"quantity control")
    return masks,v,forced


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    freeze(a.parse_args().root)
