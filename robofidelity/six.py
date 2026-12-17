"""Frozen design for the six-arm Go2 comparison. No device or network calls on import."""
from __future__ import annotations

import hashlib
import json
import math
import random
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(8441,8449))
ARMS = ("high","low","periodic","random","event","learning")
ADAPTIVE = ("event","learning")
BLOCK = 32
QUOTA = 8
TH = 149.17486248*.10


def digest(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def quota(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    return {"high":32,"low":0}.get(arm,QUOTA)


class Scheduler:
    """One shared physics call for one fixed cohort, with a causal time quota."""
    def __init__(self,arm,cohort):
        self.arm=arm
        self.k=quota(arm)
        self.index=0
        self.history=deque(maxlen=128)
        self.blocks=[]
        self.cohort=cohort
        self.fine=0

    def take(self,risk=None):
        j=self.index%BLOCK
        if not j:
            self.remaining=self.k
            seed=6028000+100000*self.cohort+self.index//BLOCK
            g=random.Random(seed)
            self.ties=[g.random() for _ in range(BLOCK)]
            self.draw=set(g.sample(range(BLOCK),self.k)) if self.arm=="random" else set()
            self.blocks.append(dict(fine=[],risk=[],forced=[],ties_seed=seed))
        row=self.blocks[-1]
        forced=self.remaining==BLOCK-j
        if self.arm in ADAPTIVE:
            if risk is None or not math.isfinite(risk) or risk<0:
                raise ValueError("invalid decision score")
            point=(risk,self.ties[j])
            row["risk"].append(risk)
            # Target upper tail fraction equals the remaining share of this block.
            # The tie key is independent of all PPO random streams.
            if self.history:
                above=sum(v>point for v in self.history)
                use=above*(BLOCK-j) < self.remaining*len(self.history)
            else:
                use=True
            choose=self.remaining>0 and (use or forced)
            if forced:
                row["forced"].append(j)
            self.history.append(point)
        else:
            choose=(self.arm=="high" or (self.arm=="periodic" and j%4==0)
                    or (self.arm=="random" and j in self.draw))
        if choose:
            row["fine"].append(j)
            self.fine+=1
            self.remaining-=1
        self.index+=1
        if self.remaining<0 or (j==31 and self.remaining):
            raise ValueError("time budget exceeded")
        return choose

    @property
    def world_steps(self):
        return 50*(self.index+self.fine)


def event_inputs(minimum,prev,sign,stopped,held):
    """Only observations available before any physics of the proposed action."""
    loaded=minimum>=TH
    swap=(~stopped)&(((sign==-1)&loaded[...,0]&loaded[...,3])|
                     ((sign==1)&loaded[...,1]&loaded[...,2]))
    lock=stopped&(held>=91)
    # The prospective unloading pair, selected by the remembered diagonal.
    first=prev[...,0].maximum(prev[...,3])
    second=prev[...,1].maximum(prev[...,2])
    unload=first.where(sign>0,second)<1.
    return swap,lock,unload


def bucket(sw,lk,unload,stopped,sign):
    return (sw.long()+2*lk.long()+4*unload.long()+8*stopped.long()+16*(sign!=0).long())


def calibration():
    """Binned squared TD drift from the development half of one earlier pilot."""
    import torch as t
    import numpy as np
    manifest=json.loads((ROOT/"data/bundles.json").read_bytes())["bundles"]["learning-panels.zip"]["members"]
    path=ROOT/"assets/panels/sensitivity_sync.npz"
    if digest(path)!=manifest[path.name][1]:
        raise ValueError("unverified calibration panel")
    with np.load(path,allow_pickle=False) as z:
        def dev(k):
            return t.from_numpy(z[k][:,:16].copy())
        stop=dev("stop")
        sign=dev("last_sign")
        sw,lk,u=event_inputs(dev("hist_min"),dev("prev_force"),sign,stop,dev("held"))
        b=bucket(sw,lk,u,stop,sign).flatten()
        assert not (dev("Lterm")|dev("Hterm")).any()
        y=((dev("Lr").double()-dev("Hr"))+.99*(dev("Lboot").double()-dev("Hboot"))).square().flatten()
    counts=t.bincount(b,minlength=32)
    sums=t.bincount(b,weights=y,minlength=32)
    values=(sums+8*y.mean())/(counts+8)
    return dict(panel=digest(path),samples=len(y),counts=counts.tolist(),mean=float(y.mean()),
                estimates=values.tolist(),prior_count=8)


class Risk:
    """Pool pre-step event opportunities or an approximate policy-gradient drift."""
    def __init__(self,arm,cal):
        import torch as t
        self.t=t
        self.arm=arm
        self.values=t.tensor(cal["estimates"],device="cuda",dtype=t.float32) if cal else None
        self.pending=[]
        self.traces={}

    def observe(self,name,j,history,shaping,cmd,x,raw,pol,trunk,done):
        if self.arm not in ADAPTIVE:
            return
        t=self.t
        previous=history.hist
        stop=cmd[:,0]==0
        sign=history.last
        sw,lk,u=event_inputs(previous.amin(0),previous[-1],sign,stop,shaping.held)
        if self.arm=="event":
            value=(sw.float()+lk.float()).mean()
        else:
            # Squared score norm of the mean head, including output bias.
            # Approximate GAE sensitivity by retaining diagonal trace energy.
            hidden=trunk(x)
            score=((raw-pol.loc)/pol.scale.square()).square().sum(1)*(hidden.square().sum(1)+1)
            carry=0. if j==0 else (.99*.95)**2*self.traces[name]*(~done)
            energy=score+carry
            self.traces[name]=energy
            drift=self.values[bucket(sw,lk,u,stop,sign)]
            value=(drift*energy).mean()/energy.mean().clamp_min(1.e-12)
        self.pending.append(value)

    def read(self,width):
        if self.arm not in ADAPTIVE:
            return None
        if len(self.pending)!=width:
            raise ValueError("missing lane risk")
        value=float(self.t.stack(self.pending).mean().item())
        self.pending.clear()
        return value
