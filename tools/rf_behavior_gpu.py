"""Per-world precision on the frozen Go2 stack. No changes to the original solver."""
from __future__ import annotations
from pathlib import Path
import os
import sys
import time
from unittest.mock import patch
import argparse
import json
import numpy as np
import torch as t
import warp as wp
from p03.cmd_common import Plant
from p07.objectives import Trace
from p02x import gpu

ROOT=Path(__file__).resolve().parents[1]
from robofidelity import rf_train as fit
from tools.rf_world_state import check,save,digest

CARRY=("qpos","qvel","qacc_warmstart","qacc","time")


def state(plant):
    return {k:wp.to_torch(getattr(plant.data,k)) for k in CARRY}


def copy_state(source,other,ids=None):
    for k,v in source.items():
        if ids is None:other[k].copy_(v)
        else:t.index_select(v,0,ids,out=other[k])


def coarse(sim):
    sim.model.opt.timestep.fill_(.0004)
    with wp.ScopedCapture() as low:
        for _ in range(5):
            sim.mw.step(sim.model,sim.data)
    sim.graph=low.graph


class WorldPlant(Plant):
    def __init__(self,n,cfg,mode):
        self.mode=mode
        check(mode in ("H","L","N","split","tolerance","repack","repack_low"),"physical mode")
        original=gpu.make
        def make(*args,**kwargs):
            created=original(*args,**kwargs)
            if mode in ("N","tolerance"):
                created[1].opt.tolerance=wp.full(n,1.e-8,dtype=wp.float32,device="cuda:0")
            return created
        with patch.object(gpu,"make",make):
            super().__init__(n,cfg)
        self.st=state(self)
        self.subsets=[]
        if mode in ("N","tolerance"):
            self.tolerance=wp.to_torch(self.model.opt.tolerance)
            check(tuple(self.tolerance.shape)==(n,),"per-world tolerance")
            if mode=="N":self.tolerance.fill_(1.e-6)
        if mode=="L":coarse(self)
        if mode in ("split","repack","repack_low"):
            # Two contiguous solver buckets, with immutable identity order in each lane on return.
            for i,k in enumerate((n//4,3*n//4)):
                part=Plant(k,cfg)
                if (i==1 and mode=="split") or mode=="repack_low":coarse(part)
                part.wp=Trace(part)
                self.subsets.append((part,state(part)))
        self.wp=Trace(self)

    def execute(self,actions,bias,down,selection):
        if self.mode=="tolerance":
            self.tolerance.copy_(t.where(selection,1.e-8,1.e-6))
        if not self.subsets:
            return super().step(actions,bias,down)
        order=t.argsort(selection.int(),descending=True,stable=True)
        out=[]
        for (part,target),ids in zip(self.subsets,order.split((self.n//4,3*self.n//4)),strict=True):
            copy_state(self.st,target,ids)
            result=part.step(actions.index_select(0,ids),bias.index_select(0,ids),down.index_select(0,ids))
            for k,v in self.st.items():v.index_copy_(0,ids,target[k])
            self.u.index_copy_(0,ids,part.u)
            self.wrench.index_copy_(0,ids,part.wrench)
            self.wp.tr.index_copy_(1,ids,part.wp.tr)
            self.wp.xy.index_copy_(1,ids,part.wp.xy)
            if not out:out=[r.new_empty(self.n) for r in result]
            for dst,values in zip(out,result):dst.index_copy_(0,ids,values)
        self.wp.i+=10
        return tuple(out)


def check_mixed(n,mode,cfg):
    actual=WorldPlant(n,cfg,mode)
    full=WorldPlant(n,cfg,"H")
    low=WorldPlant(n,cfg,"L" if mode=="split" else "N")
    report={}
    gen=t.Generator(device="cuda").manual_seed(826621)
    for j in range(12):
        chosen=(t.arange(n,device="cuda")%4)==(j%4)
        action=t.randn((n,12),device="cuda",generator=gen).tanh()*.42
        bias=t.rand(n,device="cuda",generator=gen)*.012
        down=t.rand(n,device="cuda",generator=gen)*7.
        if j in (4,9):
            actual.reset((t.arange(n,device="cuda")%9)==j%9)
        for q in (full,low):copy_state(actual.st,q.st)
        a=full.execute(action,bias,down,chosen)
        b=low.execute(action,bias,down,chosen)
        y=actual.execute(action,bias,down,chosen)
        def compare(k,new,x,z):
            ref=t.where(chosen.reshape((n,)+(1,)*(x.ndim-1)),x,z)
            neq=int((ref!=new).sum())
            delta=float((ref.double()-new.double()).abs().max())
            gap=int((x!=z).sum())
            prev=report.setdefault(k,dict(mismatch=0,worst=0.,contrast=0))
            prev["mismatch"]+=neq;prev["worst"]=max(prev["worst"],delta);prev["contrast"]+=gap
        for k in CARRY:compare(k,actual.st[k],full.st[k],low.st[k])
        for k in ("tr","xy"):
            compare(k,*(getattr(q.wp,k).transpose(0,1) for q in (actual,full,low)))
        for k,x,v,z in zip(("up","fall","bad","invalid","warn"),y,a,b):
            compare(k,x,v,z)
        if mode=="tolerance":check(t.equal(actual.tolerance,t.where(chosen,1.e-8,1.e-6)),"stale tolerances")
        print(mode,j,report["qpos"],report["tr"],flush=True)
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("mode",choices=("split","tolerance"))
    p.add_argument("--n",type=int,default=4096)
    a=p.parse_args()
    check(os.environ["CODEX_HOOK"]=="0" and __debug__,"dedicated run")
    t.set_num_threads(1)
    wp.config.quiet=True;wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    fixture=ROOT/"assets/go2"
    config,pins=fit.inputs(fixture)
    with fit.physics(gpu,fixture,"fixed") as calls,t.no_grad():
        r=check_mixed(a.n,a.mode,config)
    save(a.out,dict(mode=a.mode,worlds=a.n,comparisons=a.n*12,force_readings=a.n*120,
          data=r,source=digest(__file__),physics=calls))
    check(not any(v["mismatch"] for v in r.values()) and r["qpos"]["contrast"]>0,"failed mixed implementation")
