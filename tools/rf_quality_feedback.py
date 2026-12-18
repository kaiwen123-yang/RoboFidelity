"""Supplementary fixed-confidence and history-quantile controls. No changes to fitted models."""
from __future__ import annotations
import argparse
from collections import deque
from pathlib import Path
import os
import sys
import time
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_state as st,rf_world_ppo as pr,rf_quality_rules as qr,rf_quality_targets as tg
from tools.rf_world_state import check,digest,save,load,key,TEST,STARTS

NAMES=("conf4","feedback","quantity_random")


def select(conf,draws):
    """History contains previous decisions only, with a fresh bank in every 32-action window."""
    past=deque(maxlen=8)
    bank=qr.Bank()
    masks={k:[] for k in NAMES}
    for j in range(32):
        if not past:
            wanted=4
        else:
            share=bank.remaining/(16*(32-j))
            threshold=t.quantile(t.cat(list(past)),min(1.,max(0.,1.-share)))
            wanted=int((conf[j]>threshold).sum())
        k=bank.quota(wanted)
        past.append(conf[j].clone())
        masks["conf4"].append(qr.top(conf[j],4))
        masks["feedback"].append(qr.top(conf[j],k))
        masks["quantity_random"].append(qr.top(draws[j],k))
    masks={k:t.stack(v) for k,v in masks.items()}
    check(all(int(x.sum())==128 for x in masks.values()),"budget")
    return masks,bank.forced


def row(root,s,u,p):
    source=root.parent/"gain18"
    data=pr.read(source,s,u,p)
    nets=st.networks(source,s,u)
    name=key(s,u,p)
    path=root/"rank"/(name+".json")
    check(digest(path)==load(root/"rank.json")["records"][name],"identity")
    first={ (d["axis"],d["start"]):d for d in load(path)["results"]}
    results=[]
    for axis,ref in pr.AXES.items():
        params=qr.models(root,axis)
        for i,start in enumerate(STARTS):
            z=pr.block(data,i)
            seed=516011+100000*s+100*u+10*p+start
            _,v,_=qr.allocate(z,nets,axis,params,seed)
            draws=t.rand(32,16,generator=t.Generator().manual_seed(seed))
            masks,forced=select(v["conf"],draws)
            tail=v["conf"].clone();tail[14:]=100.
            comp,_=select(tail,draws)
            check(all(t.equal(m[:14],comp[k][:14]) for k,m in masks.items()),"future-dependent")
            high=pr.variant(z,"H");low=pr.variant(z,axis)
            sets={k:tuple(t.where(m if x.ndim==2 else m[...,None],y,x) for x,y in zip(low,high))
                  for k,m in masks.items()}
            costs={k:[] for k in masks}
            for index,order in enumerate(tg.CHECKS):
                worker=pr.Replay(nets,z,pr.block(data,(i+1)%5),u,start,order)
                true=worker.update(pr.variant(z,ref))
                reference=worker.update(high)
                check(pr.distance(reference,true)["relative2"]==first[axis,start]["metrics"]["high"]["orders"][index][0],
                      "different reference")
                for k,inputs in sets.items():
                    out=worker.update(inputs)
                    cost=pr.distance(out,true)
                    costs[k].append([cost["relative2"],cost["kl"],pr.distance(out,reference)["relative2"]])
            results.append(dict(axis=axis,start=start,orders=costs,forced=forced,
                      masks={k:np.packbits(m.numpy()).tobytes().hex() for k,m in masks.items()}))
    save(root/"feedback"/(name+".json"),dict(source=digest(__file__),input=digest(path),orders=tg.CHECKS,results=results))


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("panel",type=int,choices=(2,3))
    args=a.parse_args()
    st.bind()
    base=args.root/"feedback"
    base.mkdir(exist_ok=True)
    start=time.time();rows={}
    for s,u,p in tg.cases():
        if s not in TEST or p!=args.panel:continue
        k=key(s,u,p)
        if not (base/(k+".json")).exists():row(args.root,s,u,p)
        rows[k]=digest(base/(k+".json"))
        print("verified",k,len(rows),round(time.time()-start,1),flush=True)
    save(base/f"panel{args.panel}.json",dict(start=start,end=time.time(),records=rows,source=digest(__file__)))
