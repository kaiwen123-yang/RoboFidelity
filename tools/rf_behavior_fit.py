"""Freeze decision heads from earlier trajectories only. Evaluate on disjoint archive panels."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import time
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_behavior_source import cases,INDICES,FIELDS
from tools.rf_world_state import DEV,TEST,check,digest,save,load,key
from robofidelity import behavior as rule


def distance(r,q):
    # Cost on a task-relevant physical path. Charge excess shortfall over reference;
    # separately charge absolute deviations in forward speed, posture and lateral speed.
    delta=r-q
    excess=delta.clamp_min(0)
    move=excess[...,0]+.25*delta[...,8].abs()/.1
    stop=excess[...,1]+(q[...,7]-r[...,7]).clamp_min(0)
    kick=excess[...,2]
    pose=10*delta[...,3].abs()+delta[...,9].abs()/.1+4*(excess[...,4]+excess[...,5])
    contact=delta[...,6].abs()
    return t.stack([move,stop,kick,pose,contact],-1).mean(1)


def collect(root):
    manifest=load(root/"calibration.json")
    check(len(manifest["records"])==56 and not manifest["failed"],"coverage")
    result=[]
    for s,u,p in cases():
        name=key(s,u,p)
        base=root.parent/("worlds18" if s in DEV else "gain18")
        folder=root/"calibration"
        src=base/"raw"/(name+".npz")
        resp=folder/(name+".npz")
        mobile=root.parent/"quality18/targets"/(name+".npz")
        rec=load(resp.with_suffix(".json"))
        check(rec["output"]==digest(resp) and rec["input"]==digest(base/"receipts"/(name+".json"))
              and rec["fields"]==list(FIELDS) and rec["indices"]==INDICES and
              digest(resp.with_suffix(".json"))==manifest["records"][name],"paired labels")
        check(load(mobile.with_suffix(".json"))["raw"]==digest(mobile) and
              load(base/"receipts"/(name+".json"))["file"]==digest(src),"source")
        with np.load(src,allow_pickle=False) as z:
            def take(k):
                a=z[k][INDICES]
                return t.from_numpy(a.reshape(320,*a.shape[2:]))
            cp=t.load(base.parent/"six"/"full/high"/str(s)/f"update-{u:06d}.pt",map_location="cpu",weights_only=True)
            x=rule.features(*(take(k) for k in ("q","v","hist","sg","held","cmd","obs","raw","mu")),
                            cp["logstd"].exp()[None].expand(320,-1))
        response={}
        with np.load(resp,allow_pickle=False) as payload,np.load(mobile,allow_pickle=False) as more:
            for k,ref in (("N","T"),("L","Q")):
                y=t.from_numpy(more[k+"_y"][INDICES].reshape(320,2,-1)).float()
                target=t.from_numpy(payload[ref])
                path=t.stack([distance(t.from_numpy(payload[m]),target) for m in (k,"H")],1)
                response[k]=t.cat([path,y[...,[10,2,4,6,3]]],-1)
        result.append((s,x,response))
    return result


def fit(samples,k):
    x=t.cat([x for s,x,y in samples if s in DEV])
    y=t.cat([y[k] for s,x,y in samples if s in DEV])
    check(x.shape==(10240,39) and y.shape==(10240,2,10),"fit size")
    mu=x.mean(0);sd=x.std(0).clamp_min(.001)
    unit=y.mean((0,1)).clamp_min(.00001)
    scaled=t.log1p(y/unit).clamp_max(8)
    label=scaled.flatten(1)
    z=((x-mu)/sd).clamp(-5,5)
    t.manual_seed(721808+int(k=="L"))
    net=t.nn.Sequential(t.nn.Linear(39,48),t.nn.Tanh(),t.nn.Linear(48,32),t.nn.Tanh(),t.nn.Linear(32,20))
    optim=t.optim.AdamW(net.parameters(),lr=.003,weight_decay=.01)
    for _ in range(32):
        for ids in t.randperm(len(z)).split(256):
            raw=net(z[ids])
            loss=(raw-label[ids]).square().mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            t.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            optim.step()
    with t.no_grad():
        diff=net(z).clamp(0,8).view(-1,2,10)
        d=diff[:,0]-diff[:,1]
        weights=dict(mu=mu.tolist(),sd=sd.tolist(),unit=unit.tolist(),
                     center=d.mean(0).tolist(),spread=d.std(0).clamp_min(.025).tolist())
        for j,i in enumerate((0,2,4),1):
            weights["w"+str(j)]=net[i].weight.T.tolist()
            weights["b"+str(j)]=net[i].bias.tolist()
    return weights


def validate(samples,k,model):
    weights=rule.parameters(model,"cpu")
    x=t.cat([x for s,x,y in samples if s in TEST])
    y=t.cat([y[k] for s,x,y in samples if s in TEST])
    predicted,task,learn,event,td=rule.infer(x,weights)
    check(len(x)==7680 and t.isfinite(predicted).all(),"holdout")
    raw=t.log1p(y/weights["unit"]).clamp_max(8)
    values=raw[...,:5].mean(-1).view(-1,16,2)
    check(values[...,0].sum()>0,"empty contrast")
    gen=t.Generator().manual_seed(634951)
    noise=t.rand(task.shape,generator=gen).reshape(-1,16)
    out={}
    for m in rule.RULES:
        score=rule.priority(m,*[v.reshape(-1,16) for v in (task,learn,event,td)],t.ones(len(values),1),noise)
        idx=t.argsort(score,descending=True,stable=True)[:,:4]
        chosen=t.zeros_like(score,dtype=t.bool).scatter_(1,idx,True)
        out[m]=float(t.where(chosen,values[...,1],values[...,0]).mean())
    return dict(n=len(x),cost=out,mean_low=y[:,0].mean(0).tolist(),mean_high=y[:,1].mean(0).tolist())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    r=p.parse_args().root
    t.set_num_threads(1);t.use_deterministic_algorithms(True)
    samples=collect(r)
    models={k:fit(samples,k) for k in rule.AXES}
    obj=dict(schema="rf.behavior.heads.v1",heads=rule.TARGETS,source=digest(__file__),features=digest(rule.__file__),
             prior=digest(r/"calibration.json"),trained=DEV,models=models)
    save(r/"models/local.json",obj)
    val={k:validate(samples,k,m) for k,m in models.items()}
    save(r/"checks/local-val.json",dict(held=TEST,result=val,model=digest(r/"models/local.json")))
    print({k:v["cost"] for k,v in val.items()})
