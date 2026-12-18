"""Prospective forecasts written during training. No new control labels accessible here."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch as t
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import DEV,SEEDS,check,load,save,digest
from robofidelity import behavior as rule
from robofidelity.stages import REUSE

LANDMARKS=(128,256,384,448)
HISTORY=("mean_reward","speed_mae","abs_lateral","heading_mae","falls","exchange_events","locked_windows")
KIN=("spread","command_radius","control_change","velocity","tilt","knee_delta")
RISK=tuple(k+"_"+m for k in rule.AXES for m in ("progress","stop","restart","stability","contact",
             "value","adv","clip","action","task90","restart90","stop90"))
FEATURES=dict(history=HISTORY,scale=HISTORY+KIN,physics=HISTORY+RISK,all=HISTORY+KIN+RISK,bank_only=KIN+RISK)
LAMBDA=.5


def bank(root):
    parts=[]
    raw=root.parent/"worlds18"
    for s,u in zip(DEV,(64,256,384,512)):
        name=f"{s}-{u}-0"
        source=raw/"raw"/(name+".npz")
        check(digest(source)==load(raw/"receipts"/(name+".json"))["file"],"fixed archive")
        with np.load(source,allow_pickle=False) as f:
            d={}
            for k in ("q","v","hist","sg","held","cmd","obs","noise"):
                x=f[k][::8]
                d[k]=x.reshape(-1,*x.shape[2:])
            parts.append(d)
    return {k:t.from_numpy(np.concatenate([v[k] for v in parts])) for k in parts[0]}


def prior_rows(progress,u):
    # Never read past the pre-specified checkpoint.
    with progress.open("rb") as f:lines=[json.loads(next(f)) for _ in range(u)]
    check(all(y["update"]==j+1 for j,y in enumerate(lines)),"time")
    return {k:float(np.mean([r[k] if k in r else r["counts"][k] for r in lines[-64:]])) for k in HISTORY},lines[-1]


@t.no_grad()
def features(folder,source,models,u,s):
    hist,last=prior_rows(folder/"progress.jsonl",u)
    path=folder/f"update-{u:06d}.pt"
    ck=digest(path)
    check(ck==last["checkpoint"]["sha256"],"stale snapshot")
    cp=t.load(path,map_location="cpu",weights_only=True)
    check(cp["seed"]==s and cp["update"]==u,"identity")
    state=cp["actor"]
    out=source["obs"]
    for i in ("0","2","4"):
        out=F.linear(out,state[i+".weight"],state[i+".bias"])
        if i!="4":out=F.elu(out)
    std=cp["logstd"].exp()[None].expand_as(out)
    raw=out+std*source["noise"]
    x=rule.features(*(source[k] for k in ("q","v","hist","sg","held","cmd","obs")),raw,out,std)
    hist.update(spread=float(std.mean()),command_radius=float(x[:,23].mean()),control_change=float(x[:,21].mean()),
                velocity=float(x[:,9].mean()),tilt=float(1-x[:,17].mean()),knee_delta=float(x[:,22].mean()))
    for axis,par in models.items():
        y,task,learn,event,td=rule.infer(x,par)
        for j,k in enumerate(rule.TARGETS):
            hist[axis+"_"+k]=float(y[:,0,j].mean())
        hist[axis+"_task90"]=float(task.quantile(.90))
        for key,j,column in (("restart",2,8),("stop",1,3)):
            eligible=(x[:,column]>0)
            check(eligible.any(),"absent behavior")
            hist[axis+"_"+key+"90"]=float(y[eligible,0,j].quantile(.90))
    return hist,ck


def ridge(inputs,out,names):
    x=np.array([[row[k] for k in names] for row in inputs],float)
    y=np.array(out,dtype=float)
    center=x.mean(0)
    scale=x.std(0).clip(min=1.e-6)
    v=((x-center)/scale).clip(-4,4)
    beta=np.linalg.solve(v.T@v+LAMBDA*len(v)*np.eye(v.shape[1]),v.T@(y-y.mean(0)))
    return dict(names=names,center=center.tolist(),scale=scale.tolist(),baseline=y.mean(0).tolist(),beta=beta.tolist())


def predict(d,model):
    x=np.array([d[k] for k in model["names"]],float)
    return (np.clip((x-model["center"])/model["scale"],-4,4)@model["beta"]+
            model["baseline"]).clip(0,1).tolist()


def setup(root):
    m=load(root/"models/local.json")
    return bank(root),{k:rule.parameters(v,"cpu") for k,v in m["models"].items()}


def fit(root):
    source,models=setup(root)
    history=load(root/"historical.json")
    rows=[]
    for method,meta in history["prior"].items():
        base=root.parent/("six" if method in REUSE else "stages18")
        check(digest(base/"records"/(method+"-512.json"))==meta["training"] and
              digest(base/"scores"/(method+"-512.json"))==meta["score"],"longitudinal provenance")
        for s in SEEDS:
            y=[v/(1152 if k=="fall" else 960) for k,v in zip(history["fields"],meta["cases"][str(s)])]
            for u in LANDMARKS:
                x,ck=features(base/"full"/method/str(s),source,models,u,s)
                rows.append(dict(method=method,update=u,seed=s,inputs=x,ck=ck,label=y))
        print("historical",method,len(rows),flush=True)
    fits={}
    for u in LANDMARKS:
        a=[r for r in rows if r["update"]==u]
        fits[u]={k:ridge([r["inputs"] for r in a],[r["label"] for r in a],cols) for k,cols in FEATURES.items()}
    save(root/"models/forecast.json",dict(schema="rf.behavior.forecast.v1",source=digest(__file__),
        local=digest(root/"models/local.json"),fields=history["fields"],fit=fits,n=len(rows),
        bank=len(source["q"]),data=digest(root/"historical.json"),ridge=LAMBDA))
    save(root/"models/historical-features.json",dict(rows=rows))


def issue(root,base,step,dest):
    source,models=setup(root)
    learned=load(root/"models/forecast.json")
    run=load(base/"run.json")
    check(learned["source"]==digest(__file__) and learned["local"]==digest(root/"models/local.json"),
          "changed model")
    check(step in LANDMARKS and len(run["seeds"])==8,"landmark")
    report={}
    for seed in run["seeds"]:
        f,ck=features(base/str(seed),source,models,step,seed)
        report[seed]=dict(checkpoint=ck,inputs=f,estimates={k:predict(f,d) for k,d in learned["fit"][str(step)].items()})
    live=load(base/"live.json")["update"]
    check(step<=live<512,"forecast not prospective")
    save(dest,dict(schema="rf.behavior.prediction.v1",step=step,at_update=live,created=time.time(),
        run=digest(base/"run.json"),model=digest(root/"models/forecast.json"),rows=report))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--issue",type=Path)
    cli.add_argument("--step",type=int)
    cli.add_argument("--out",type=Path)
    a=cli.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0" and __debug__,"CPU")
    t.set_num_threads(1)
    if a.issue:issue(a.root,a.issue,a.step,a.out)
    else:fit(a.root)
