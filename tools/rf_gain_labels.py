"""Factorial refinements and complete-list costs across independently drawn PPO orders."""
from __future__ import annotations
import argparse
import hashlib
import time
from pathlib import Path
import sys
import numpy as np
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_world_rank as rank, rf_world_state as st
from tools.rf_world_ppo import (Replay,AXES,STARTS,N,K,DEV,TEST,UPDATES,key,check,load,save,digest,
                                mix,random_mask,mask,block,variant,distance,read)
from tools.rf_gain_queue import tasks

BASIC=("force","speed","event","td","energy","signed")
RANDOM=tuple("rnd"+str(j) for j in range(4))
SAMPLES=8


def check_inputs(root):
    p=load(root/"design.json")
    for f,h in p["inputs"].items():check(digest(ROOT/f)==h,"code drift "+f)
    for f,h in p["previous"].items():check(digest(root.parent/"worlds18"/f)==h,"prior drift "+f)
    check(not set(p["fit_orders"])&set(p["test_orders"]),"overlapping permutation sets")
    return p


def pack(m):
    check(tuple(m.shape)==(32,16) and m.dtype==t.bool and bool((m.sum(1)==4).all()),"physical budget")
    return np.packbits(m.numpy()).tobytes().hex()


def unpack(encoded):
    m=t.from_numpy(np.unpackbits(np.frombuffer(bytes.fromhex(encoded),dtype=np.uint8)).reshape(32,16)).bool()
    check(pack(m)==encoded,"corrupt mask")
    return m


def randoms(seed,u,p,start):
    return {k:random_mask(seed,u,p,start,j) for j,k in enumerate(RANDOM)}


def factorial(home,seed,u,p,start):
    """At eight stratified times draw two disjoint swaps. Preserve the original A pairing."""
    rng=np.random.default_rng(1810401+10000*seed+start+p*500+u*100)
    other=np.random.default_rng(np.random.SeedSequence([31987,seed,u,p,start]))
    active={j*4+int(other.integers(4)) for j in range(SAMPLES)}
    pairs=[];masks={}
    for j in range(32):
        hi=t.where(home[j])[0].numpy()
        lo=t.where(~home[j])[0].numpy()
        a,b=int(rng.choice(hi)),int(rng.choice(lo))
        if j not in active:continue
        c,d=int(other.choice(hi[hi!=a])),int(other.choice(lo[lo!=b]))
        pairs.append([j,a,b,c,d])
        for suffix,pair in (("a",[(a,b)]),("b",[(c,d)]),("ab",[(a,b),(c,d)])):
            m=home.clone()
            for x,y in pair:
                m[j,x]=False;m[j,y]=True
            masks[f"{j}{suffix}"]=m
    return pairs,masks


def whole(seed,u,p,start,scores):
    masks=randoms(seed,u,p,start)
    masks.update({k:mask(scores[k]) for k in BASIC})
    rng=t.Generator().manual_seed(980501+seed*100000+u*100+p*7+start)
    z=t.stack([scores[k].double() for k in BASIC])
    z=((z-z.mean(-1,keepdim=True))/z.std(-1,keepdim=True).clamp_min(1.e-8)).clamp(-4,4)
    for i in range(4):
        coeff=t.randn(len(z),1,1,generator=rng)
        noise=t.randn(32,N,generator=rng)
        masks["mix"+str(i)]=mask((coeff*z).sum(0)+noise)
    return masks


def evaluate(nets,z,probe,u,start,axis,ref,masks,orders,second=False):
    """Re-run all 32 optimizer steps on every distinct mask. Restore Adam before each one."""
    lo=variant(z,axis)
    hi=variant(z,"H")
    inputs={"high":hi,"low":lo}
    seen={};alias={}
    for name,m in masks.items():
        bits=pack(m)
        if bits in seen:
            alias[name]=seen[bits]
        else:
            inputs[name]=mix(lo,hi,m)
            seen[bits]=name
    rows=[]
    for perm in orders:
        replay=Replay(nets,z,probe,u,start,perm)
        target=replay.update(variant(z,ref))
        outputs={k:replay.update(v) for k,v in inputs.items()}
        check(all(t.equal(x,y) for x,y in zip(outputs["rnd0"],replay.update(inputs["rnd0"]))),"Adam repeat")
        metrics={}
        for k,estimate in outputs.items():
            d=distance(estimate,target)
            values=[d["relative2"],d["kl"]]
            if second:values.extend([distance(estimate,outputs["high"])["relative2"],d["absolute"]])
            metrics[k]=values
        metrics.update({k:metrics[v] for k,v in alias.items()})
        rows.append(dict(order=perm,metrics=metrics))
    return rows


def make(root,seed,u,p):
    st.bind()
    plan=check_inputs(root)
    check((seed,u,p) in tasks("labels"),"development only")
    previous=root.parent/"worlds18"
    name=key(seed,u,p)
    check(load(previous/"states.json")["records"][name]==digest(previous/"receipts"/(name+".json")),
          "state receipt")
    data=read(previous,seed,u,p)
    nets=st.networks(previous,seed,u)
    model=rank.validate_model(previous)
    swaps=rank.swap_data(previous,seed,u,p)
    start_time=time.monotonic()
    records=[]
    for i,start in enumerate(STARTS):
        z=block(data,i)
        for axis,ref in AXES.items():
            scores=rank.predict(z,nets,model,axis)
            whole_masks=whole(seed,u,p,start,scores)
            pairs,options=factorial(whole_masks["rnd0"],seed,u,p,start)
            rows=evaluate(nets,z,block(data,(i+1)%5),u,start,axis,ref,{**whole_masks,**options},plan["fit_orders"])
            baseline=swaps[start,axis]
            check(rows[0]["metrics"]["rnd0"][0]==baseline["home"]["relative2"],"random control drift")
            for j,a,b,_,_ in pairs:
                prev=baseline["swaps"][j]
                check((a,b)==(prev["drop"],prev["add"]) and
                      rows[0]["metrics"][str(j)+"a"][0]==prev["after"]["relative2"],"single-swap drift")
            records.append(dict(start=start,axis=axis,pairs=pairs,whole={k:pack(m) for k,m in whole_masks.items()},
                                orders=rows))
            print(name,start,axis,round(time.monotonic()-start_time,2),flush=True)
    save(root/"labels"/(name+".json"),dict(seed=seed,update=u,panel=p,source=digest(__file__),
        design=digest(root/"design.json"),parent=digest(previous/"receipts"/(name+".json")),
        blocks=records,seconds=time.monotonic()-start_time))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("case",nargs=3,type=int)
    args=cli.parse_args()
    make(args.root,*args.case)
