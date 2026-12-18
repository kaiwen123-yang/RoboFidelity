"""Supplementary swap-confidence controls. Same event/TD home, fixed masks, no tuning."""
import argparse
import hashlib
import os
import time
import sys
from pathlib import Path
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_quality_rules as rules,rf_world_state as st,rf_quality_targets as tg,rf_world_ppo as pr
from tools.rf_world_state import check,digest,load,save,TEST,key,STARTS

CUTS={"any":0.,"locked":.10,"quarter":.25,"half":.50,"one":1.}


def decisions(priority,td,votes,rng):
    home=rules.top(priority.double()*50.+td.clamp(-10,10),4)
    free=t.where(home&(priority==0))[0]
    available=t.where(~home)[0]
    out={k:home.clone() for k in ("stay","placebo",*CUTS)}
    if len(free)>0:
        difference=votes[:,available,None]-votes[:,None,free]
        worst=difference.amin(0)
        i,j=divmod(int(worst.argmax()),len(free))
        for k,cut in CUTS.items():
            if float(worst[i,j])>cut:
                out[k][available[i]]=True
                out[k][free[j]]=False
        if not t.equal(out["locked"],home):
            # Same time, same number of seats, same exclusions. Random assignment.
            out["placebo"][int(rng.choice(available.numpy()))]=True
            out["placebo"][int(rng.choice(free.numpy()))]=False
    check(t.equal(out["locked"],rules.guard(priority,td,votes)[0]),"different main policy")
    return out


def run(root,s,u,p):
    base=root.parent/"gain18"
    name=key(s,u,p)
    zall=pr.read(base,s,u,p)
    nets=st.networks(base,s,u)
    old=root/"rank"/(name+".json")
    check(digest(old)==load(root/"rank.json")["records"][name],"primary evidence")
    locked=load(old)
    blocks=[]
    for axis,ref in pr.AXES.items():
        models=rules.models(root,axis)
        for i,start in enumerate(STARTS):
            z=pr.block(zall,i)
            rng=np.random.default_rng([921225,s,u,p,start])
            _,v,_=rules.allocate(z,nets,axis,models,516011+s*100000+u*100+10*p+start)
            picks=[decisions(v["priority"][j],v["td"][j],v["votes"][:,j],rng) for j in range(32)]
            masks={k:t.stack([q[k] for q in picks]) for k in picks[0]}
            receipt=next(d["metrics"]["guard"] for d in locked["results"] if d["start"]==start and d["axis"]==axis)
            encoded={k:np.packbits(m.numpy()).tobytes().hex() for k,m in masks.items()}
            check(receipt["mask"]==encoded["locked"],"primary mask")
            low=pr.variant(z,axis);high=pr.variant(z,"H")
            arms={k:pr.mix(low,high,m) for k,m in masks.items()}
            values={k:[] for k in masks}
            for permidx,perm in enumerate(tg.CHECKS):
                obj=pr.Replay(nets,z,pr.block(zall,(i+1)%5),u,start,perm)
                target=obj.update(pr.variant(z,ref))
                cached={}
                for k,mask in encoded.items():
                    if mask not in cached:
                        cached[mask]=pr.distance(obj.update(arms[k]),target)
                    values[k].append([cached[mask]["relative2"],cached[mask]["kl"]])
                check(values["locked"][-1]==receipt["orders"][permidx][:2],"primary cost")
            blocks.append(dict(axis=axis,start=start,masks=encoded,costs=values))
    save(root/"abstain"/(name+".json"),dict(source=digest(__file__),parent=digest(old),blocks=blocks))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("panel",type=int,choices=(2,3))
    a=cli.parse_args()
    st.bind()
    started=time.time()
    directory=a.root/"abstain"
    directory.mkdir(exist_ok=True)
    results={}
    for s,u,p in tg.cases():
        if s not in TEST or p!=a.panel:continue
        name=key(s,u,p)
        if not (directory/(name+".json")).exists():run(a.root,s,u,p)
        results[name]=digest(directory/(name+".json"))
        print("verified",name,len(results),round(time.time()-started,1),flush=True)
    save(directory/f"index-{a.panel}.json",dict(start=started,end=time.time(),records=results,source=digest(__file__)))
