"""Mechanism labels from paired physics; never expose these to online decisions."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,digest,save,load,key,DEV,TEST,STARTS

SIGNALS=("force","motion","value","action","adv","sign","clip","swap","lock","term","td")
ORDERS=(61301,61302,61303,61304)
CHECKS=(61511,61512,61513,61514)


def cases():
    return [(s,u,p) for s in DEV for u in (64,256,384,512) for p in (0,1)]+[
           (s,u,p) for s in TEST for u in (128,320,448) for p in (2,3)]


def gae(td,done):
    a=td.clone()
    for j in range(30,-1,-1):a[j]+=.99*.95*a[j+1]*(~done[j])
    return a


def standard(a):
    return (a-a.mean(-1,keepdim=True))/(a.std(-1,keepdim=True)+1.e-8)


def change(adv,done,td,term,ratios):
    """One change at each possible position; return affected GAE, sign and clipping statistics."""
    import torch as t
    x=adv.flatten()
    adv0=standard(x)
    nextadv=t.cat([adv[1:],t.zeros_like(adv[:1])],0)
    shock=td+.99*.95*nextadv*(~term)-adv
    bank=x.repeat(x.numel(),1)
    idx=t.arange(len(x))
    carry=shock.flatten().clone()
    for lag in range(32):
        col=idx[lag*16:]-lag*16
        bank[idx[lag*16:],col]+=carry[lag*16:]
        if lag<31:
            carry[(lag+1)*16:].mul_(.99*.95).mul_(~done.flatten()[:-(lag+1)*16])
    a=standard(bank)
    flips=(a>0)!=(adv0>0)
    clip=t.zeros(len(x),dtype=t.double)
    for ratio in ratios:
        old=((adv0>0)&(ratio>1.2))|((adv0<0)&(ratio<.8))
        new=((a>0)&(ratio>1.2))|((a<0)&(ratio<.8))
        clip+=(old!=new).sum(1)/len(ratios)
    return ((a-adv0).square().sum(1).sqrt().reshape(32,16),flips.sum(1).reshape(32,16),
            clip.reshape(32,16),bank)


def components(z,nets,alternative,ref,ratios):
    import torch as t
    old=z["old"].double()
    def td(k):return z[k+"_parts"].double().sum(-1)-old
    done=z[ref+"_term"]
    term=z[alternative+"_term"]
    g=gae(td(ref),done)
    mag,flip,clipped,bank=change(g,done,td(alternative),term,ratios)
    for ix in (0,37,295,511):
        row=td(ref);mask=done.clone()
        row.flatten()[ix]=td(alternative).flatten()[ix]
        mask.flatten()[ix]=term.flatten()[ix]
        check(t.allclose(gae(row,mask).flatten(),bank[ix],atol=1.e-11,rtol=1.e-12),"single change")
    actor=nets[0]
    def action(k):
        q,v=z[k+"_q"],z[k+"_v"]
        from p03.cmd_common import PHASE,observation
        obs=observation((q[...,7:]-z["q"][...,7:]+z["obs"][...,:12]).flatten(0,1),
            v[...,6:].flatten(0,1),(.5*(v[...,3:6]+z["v"][...,3:6])).flatten(0,1),
            (z["gyro"]+.02*(v[...,5]-z["cmd"][...,1])).flatten(),z["raw"].tanh().flatten(0,1),
            z["nx"].flatten(0,1),(z["phase"]+PHASE).flatten(),"track")
        return actor(obs).tanh().reshape(32,16,-1)*t.tensor([.18,.32,.4]*4)
    def diff(k):return z[alternative+"_"+k].double()-z[ref+"_"+k].double()
    vals=[.002*diff("force").abs().sum((-2,-1)),diff("v")[...,:3].norm(dim=-1),
          .99*diff("boot").abs(),(action(alternative)-action(ref)).double().square().mean(-1).sqrt(),
          mag,flip,clipped,diff("swap").abs(),diff("lock").abs(),diff("term").abs(),
          (td(alternative)-td(ref)).abs()]
    return t.stack([v.double() for v in vals],-1)


def case(root,s,u,p):
    import torch as t
    import numpy as np
    from tools import rf_world_state as st,rf_world_ppo as pr,rf_gain_rules as rules,rf_world_rank as rank
    from torch.distributions import Normal
    st.bind()
    base=root.parent/("worlds18" if s in DEV else "gain18")
    waves=load(base/("states.json" if s in DEV else "collect.json"))
    orders=ORDERS if s in DEV else CHECKS
    name=key(s,u,p)
    record=digest(base/"receipts"/(name+".json"))
    check(waves["records"][name]==record and (s,u,p) in cases(),"unplanned")
    nets=st.networks(base,s,u)
    previous=rank.validate_model(root.parent/"worlds18")
    data=pr.read(base,s,u,p)
    saved={}
    for i,start in enumerate(STARTS):
        z=pr.block(data,i)
        for axis,ref in pr.AXES.items():
            features=rules.inputs(rank.prior(z),nets,previous,axis)[0]
            ratios=[]
            for order in orders:
                replay=pr.Replay(nets,z,pr.block(data,(i+1)%5),u,start,order)
                replay.update(pr.variant(z,ref))
                with t.no_grad():
                    new=Normal(replay.actor(replay.obs),replay.ls.exp()).log_prob(replay.raw).sum(1)
                    ratios.append((new-replay.logp).exp().double())
            with t.no_grad():
                arr=t.stack([components(z,nets,k,ref,ratios) for k in (axis,"H")],2)
            check(bool(t.isfinite(arr).all()) and bool((arr>=0).all()),"response")
            saved.setdefault(axis+"_x",[]).append(features.numpy())
            saved.setdefault(axis+"_y",[]).append(arr.numpy())
        print(name,start,flush=True)
    file=root/"targets"/(name+".npz")
    with file.with_suffix(".partial").open("xb") as f:np.savez_compressed(f,**{k:np.concatenate(v) for k,v in saved.items()})
    file.with_suffix(".partial").replace(file)
    save(file.with_suffix(".json"),dict(seed=s,update=u,panel=p,source=digest(__file__),signals=SIGNALS,
            receipt=record,orders=orders,raw=digest(file),design=digest(root/"design.json")))


def batch(root,workers):
    start=time.time()
    (root/"targets").mkdir(exist_ok=True)
    def one(job):
        name=key(*job)
        dst=root/"targets"/(name+".json")
        if not dst.exists():
            with (root/"logs"/("signals-"+name+".log")).open("xb") as f:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),"--case",*map(str,job)],
                    check=True,stdout=f,stderr=subprocess.STDOUT)
        check(load(dst)["raw"]==digest(dst.with_suffix(".npz")) and
              load(dst)["source"]==digest(__file__),"check targets")
        return digest(dst)
    failed=[];records={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        items={pool.submit(one,j):key(*j) for j in cases()}
        for f in as_completed(items):
            name=items[f]
            try:
                records[name]=f.result()
                print("verified",len(records),name,flush=True)
            except Exception:
                failed.append(name);traceback.print_exc()
    save(root/"targets.json",dict(records=records,failed=failed,workers=workers,source=digest(__file__),
                                 start=start,end=time.time()))
    check(not failed and len(records)==56,"unfinished targets")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--case",nargs=3,type=int)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","cpu")
    if a.case:case(a.root,*a.case)
    else:batch(a.root,a.workers)
