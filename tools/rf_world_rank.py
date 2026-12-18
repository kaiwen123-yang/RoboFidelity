"""Learn signed swap effects only on development seeds; audit paired held-out PPO replays."""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import torch as t
import numpy as np

from tools import rf_world_ppo as pr
from tools import rf_world_state as st
from tools.rf_world_ppo import (ROOT,STARTS,N,K,DEV,TEST,UPDATES,AXES,PERMS,check,load,save,digest,
                                block,variant,mix,mask,key,random_mask,read,distance,Replay)
from robofidelity.six import event_inputs,TH

SCORES=("force","event","speed","td","energy","signed")
BASE=(*SCORES,"shuffled","rnd0","rnd1","rnd2","rnd3")
POST=("merged","best_swap","known_td")
ALLOWED=("hist","sg","held","cmd","v","q","kin","obs","raw","mu","serial","last")
RIDGE=.05


def features(z,nets):
    # Require a whitelist rather than allowing the score to read post-step arrays.
    check(set(z)==set(ALLOWED),"future information")
    h=z["hist"]
    prev=h[:,:,-1]
    peak=prev.amax(-1)
    minimum=h.amin(2)
    stopped=z["cmd"][:,:,0]==0
    sw,lock,unload=event_inputs(minimum,prev,z["sg"],stopped,z["held"])
    speed=z["v"][:,:,:2].norm(dim=-1)
    gap=z["kin"][...,0].float()
    vz=z["kin"][...,1].float()
    yaw=z["cmd"][:,:,1]
    with t.no_grad():
        hidden=nets[0][:-1](z["obs"])
        sq=((z["raw"]-z["mu"])/(2*nets[3]).exp()).square().sum(-1)*(1+hidden.square().sum(-1))
        energy=sq.clone()
        for j in range(1,32):
            energy[j]+=(.99*.95)**2*energy[j-1]*(z["serial"][j]==z["serial"][j-1])
    tick=t.arange(32)[:,None].expand_as(speed).float()/31
    f=dict(sw=sw,lock=lock,unload=unload,stopped=stopped,known=z["sg"]!=0,held=z["held"]/101.,
           heading=yaw.abs(),command=z["cmd"][:,:,0],restart=z["cmd"][:,:,2],
           force=t.log1p(peak.clamp_min(0)),loaded=(prev>=TH).float().sum(-1),
           borderline=(prev-TH).abs().amin(-1),near=(prev-1.).abs().amin(-1),
           load_change=(prev-h[:,:,0]).abs().amax(-1),weak=(minimum-TH).abs().amin(-1),
           penetration=gap.amin(-1),gap=gap.abs().amin(-1),impact=(-vz).amax(-1),
           touchdown=((gap>0)&(gap+.02*vz<=0)).float().sum(-1),
           joint=z["v"][:,:,6:].norm(dim=-1),rotation=z["v"][:,:,3:6].norm(dim=-1),
           speed=speed,error=(speed-z["cmd"][:,:,0]).abs(),vertical=z["v"][:,:,2].abs(),
           height=z["q"][:,:,2],action=(z["raw"].tanh()-z["last"]).norm(dim=-1),
           energy=t.log1p(energy),time=tick,boundary=(tick==0)|(tick==1))
    x=t.stack([v.double() for v in f.values()],-1)
    check(t.isfinite(x).all(),"invalid features")
    return x,tuple(f),dict(force=peak,event=2*sw.float()+lock.float(),speed=speed),energy.double()


def prior(z):
    return {k:z[k] for k in ALLOWED}


def design(x,mean,sd):
    v=((x-mean)/sd).clamp(-5,5)
    return t.cat([v,v.square(),v*v[...,0:1],v*v[...,3:4],v*v[...,-3:-2]],-1)


def ridge(x,y):
    return t.linalg.solve(x.T@x+RIDGE*len(x)*t.eye(x.shape[1],dtype=x.dtype),x.T@y)


def swap_data(root,s,u,p):
    name=key(s,u,p)
    path=root/"swaps"/(name+".json")
    r=load(path)
    check(r["input"]==digest(root/"receipts"/(name+".json")) and r["source"]==digest(pr.__file__)
          and r["perm"]==PERMS[0] and (r["seed"],r["update"],r["panel"])==(s,u,p),"swap inputs")
    pairs={(x["start"],x["axis"]):x for x in r["runs"]}
    check(len(pairs)==10 and all(len(x["swaps"])==32 and x["repeat"] for x in pairs.values()),"swap coverage")
    return pairs


def fit(root):
    st.bind()
    features_all=[]
    labels={k:[] for k in AXES}
    pairs={k:[] for k in AXES}
    receipts={}
    for s in DEV:
        for u in UPDATES:
            nets=st.networks(root,s,u)
            for p in (0,1):
                a=read(root,s,u,p)
                results=swap_data(root,s,u,p)
                receipts[key(s,u,p)]=digest(root/"swaps"/(key(s,u,p)+".json"))
                for i,start in enumerate(STARTS):
                    z=block(a,i)
                    x,names,_,_=features(prior(z),nets)
                    features_all.append(x)
                    for axis in AXES:
                        difference=z[axis+"_parts"].sum(-1)-z["H_parts"].sum(-1)
                        labels[axis].append(difference.double().square())
                        pairs[axis].append(results[start,axis]["swaps"])
    x=t.stack(features_all)
    mean=x.flatten(0,2).mean(0)
    sd=x.flatten(0,2).std(0).clamp_min(1.e-8)
    phi=design(x,mean,sd)
    models={}
    for k in AXES:
        y=t.stack(labels[k])
        # TD baseline fits squared discrepancy. Signed fit uses full PPO effects.
        target=t.log1p(y/mean_floor(y))
        td=ridge(phi.flatten(0,2),target.flatten()-target.mean())
        dx=[];dy=[]
        for j,group in enumerate(pairs[k]):
            for i,r in enumerate(group):
                check(i==r["tick"],"time index")
                dx.append(phi[j,i,r["add"]]-phi[j,i,r["drop"]])
                dy.append(r["scaled"])
        signed=ridge(t.stack(dx),t.tensor(dy,dtype=t.double))
        models[k]=dict(td=td.tolist(),signed=signed.tolist(),exchange_examples=len(dy),td_examples=y.numel())
    result=dict(schema="rf.world.model.v1",dev=list(DEV),test=list(TEST),receipts=receipts,
                source=digest(__file__),inputs=digest(root/"design.json"),features=names,
                mean=mean.tolist(),sd=sd.tolist(),ridge=RIDGE,models=models)
    save(root/"models/signed.json",result)
    print("trained",list(receipts),flush=True)


def mean_floor(y):
    return max(float(y.mean()),1.e-16)


def predict(z,nets,model,axis):
    x,names,rules,energy=features(prior(z),nets)
    check(list(names)==model["features"],"feature version")
    def tensor(v):return t.tensor(v,dtype=t.double)
    phi=design(x,tensor(model["mean"]),tensor(model["sd"]))
    logtd=phi@tensor(model["models"][axis]["td"])
    rules["td"]=logtd
    rules["energy"]=logtd+energy.clamp_min(1.e-20).log()
    rules["signed"]=phi@tensor(model["models"][axis]["signed"])
    return rules


def choose(z,nets,model,axis,swap,seed,u,p,start):
    scores=predict(z,nets,model,axis)
    masks={k:mask(score) for k,score in scores.items()}
    for j in range(4):
        masks["rnd"+str(j)]=random_mask(seed,u,p,start,j)
    # Same signed selection density, permuted identities; no outcome in this negative control.
    gen=t.Generator().manual_seed(seed*1000000+1000*u+500*p+start)
    order=t.stack([t.randperm(N,generator=gen) for _ in range(32)])
    masks["shuffled"]=masks["signed"].gather(1,order)
    home=masks["rnd0"]
    merged=home.clone()
    best=home.clone()
    best_row=max(swap["swaps"],key=lambda r:r["gain"])
    diagnostics={n:[] for n in SCORES}
    for j,r in enumerate(swap["swaps"]):
        a,b=r["drop"],r["add"]
        check(j==r["tick"] and home[j,a] and not home[j,b],"swap identity")
        if r["gain"]>0:
            merged[j,a]=False;merged[j,b]=True
            if r is best_row:
                best[j,a]=False;best[j,b]=True
        for name in SCORES:
            diff=float(scores[name][j,b]-scores[name][j,a])
            diagnostics[name].append(1 if diff>0 else -1 if diff<0 else 0)
    masks.update(merged=merged,best_swap=best)
    true=z[AXES[axis]+"_parts"].sum(-1)
    # Hindsight proxy. The combined swaps are scored again, never treated as additive.
    masks["known_td"]=mask((z[axis+"_parts"].sum(-1)-true).square()-(z["H_parts"].sum(-1)-true).square())
    return masks,diagnostics


def ablations(z,axis):
    base=variant(z,"H")
    low=variant(z,axis)
    rows={}
    for j,k in enumerate(pr.FAMILIES):
        parts,lab,done=base
        parts=parts.clone()
        if k=="label":
            lab=low[1]
        elif k=="termination":
            done=low[2]
            parts[...,3]=low[0][...,3]
            parts[...,4]=.99*z["H_boot"]*(~done)
        elif k=="bootstrap":
            parts[...,4]=.99*z[axis+"_boot"]*(~done)
        else:
            parts[...,j]=low[0][...,j]
        rows["only_"+k]=parts,lab,done
    if axis=="L":
        rows.update(Hraw=variant(z,"Hraw"),Lraw=variant(z,"Lraw"),F=variant(z,"F"))
    return rows


def physical(z,axis):
    x,y=z[axis+"_parts"],z["H_parts"]
    return dict(changed_swap=int((z[axis+"_swap"]!=z["H_swap"]).sum()),
                changed_hold=int((z[axis+"_lock"]!=z["H_lock"]).sum()),
                changed_done=int((z[axis+"_term"]!=z["H_term"]).sum()),
                force_mae=float((z[axis+"_force"]-z["H_force"]).abs().mean()),
                speed_mae=float((z[axis+"_speed"]-z["H_speed"]).abs().mean()),
                td_rms=float((x.sum(-1)-y.sum(-1)).square().mean().sqrt()),
                label_rms=float((z[axis+"_label"]-z["H_label"]).square().mean().sqrt()),
                command_stop=int((z["cmd"][...,0]==0).sum()),restart=int(z["cmd"][...,2].sum()))


def validate_model(root):
    model=load(root/"models/signed.json")
    check(model["dev"]==list(DEV) and model["test"]==list(TEST) and not set(DEV)&set(TEST)
          and model["inputs"]==digest(root/"design.json") and model["source"]==digest(__file__)
          and set(model["receipts"])=={key(s,u,p) for s in DEV for u in UPDATES for p in (0,1)},"held out split")
    return model


def audit(root,seed,u,p):
    check(seed in TEST,"validation only")
    st.bind()
    started=time.monotonic()
    name=key(seed,u,p)
    model=validate_model(root)
    a=read(root,seed,u,p)
    nets=st.networks(root,seed,u)
    swaps=swap_data(root,seed,u,p)
    results=[]
    for i,start in enumerate(STARTS):
        z=block(a,i)
        for axis,ref in AXES.items():
            swap=swaps[start,axis]
            masks,diagnostics=choose(z,nets,model,axis,swap,seed,u,p,start)
            record=dict(start=start,axis=axis,ref=ref,physics=physical(z,axis),predictions=diagnostics,
                        selected={k:np.packbits(v.numpy()).tobytes().hex() for k,v in masks.items()},perms=[])
            low=variant(z,axis);high=variant(z,"H")
            inputs=dict(high=high,low=low,**ablations(z,axis))
            inputs.update({k:mix(low,high,m) for k,m in masks.items()})
            for perm in PERMS:
                replay=Replay(nets,z,block(a,(i+1)%len(STARTS)),u,start,perm)
                truth=replay.update(variant(z,ref))
                updates={k:replay.update(values) for k,values in inputs.items()}
                check(all(t.equal(l,r) for l,r in zip(updates["high"],replay.update(high))),"repeat")
                refs={"strict":truth,"original":updates["high"]}
                if axis=="L":refs["fine"]=updates["F"]
                errors={pin:{k:distance(val,other) for k,val in updates.items()} for pin,other in refs.items()}
                if perm==PERMS[0]:
                    check(errors["strict"]["rnd0"]==swap["home"],"home replay")
                    check(abs(errors["strict"]["best_swap"]["relative2"]-
                              min([swap["home"]["relative2"]]+[d["after"]["relative2"] for d in swap["swaps"]]))<1.e-14,
                          "single exchange replay")
                record["perms"].append(dict(perm=perm,errors=errors))
            results.append(record)
            print(name,start,axis,round(time.monotonic()-started,2),flush=True)
    save(root/"results"/(name+".json"),dict(schema="rf.world.held.v1",seed=seed,update=u,panel=p,
         input=digest(root/"swaps"/(name+".json")),model=digest(root/"models/signed.json"),source=digest(__file__),
         results=results,seconds=time.monotonic()-started))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("job",nargs="*",type=int)
    a=cli.parse_args()
    if a.job:audit(a.root,*a.job)
    else:fit(a.root)
