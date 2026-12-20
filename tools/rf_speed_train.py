"""Isolated Go2 PPO experiments with variable total work and private whole-action choices."""
from pathlib import Path
import argparse
import json
import hashlib
import inspect
import os
import sys
import time
from types import SimpleNamespace
from contextlib import contextmanager
from unittest.mock import patch
import torch as t
import numpy as np
import warp as wp

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_train as trainer,rf_behavior_gpu as device
from tools.rf_world_state import check,digest,load,save
from robofidelity import behavior, speed_solver
from p03.cmd_common import Plant
from p07.objectives import Trace

MODES=("fine","coarse","period","dynamic","protected","offset","fixedrate")
PIN="aa6365fa59e5316d979374ed93dd534cef1af040272791107f4f4377328b0dea"
SEEDS=list(range(965001,965009))


class Decision:
    def __init__(self,args,unused):
        self.seeds=args.seeds
        self.width=len(args.seeds)
        self.cohort=args.cohort
        self.arm=args.arm
        self.mode="H"
        self.idx=0
        self.clock_checks=[]
        self.pending=[]
        self.adv={}
        self.count={s:0 for s in self.seeds}
        self.traces=[]
        self.out=args.out
        self.file=(args.out/"masks.bin").open("xb")
        bank=load(args.budget)["heads"]["L128"]
        head=bank["whole"]
        self.threshold=bank["thresholds"]["learn"][bank["selected"]]
        self.columns=t.tensor(head["columns"],dtype=t.long,device="cuda")
        self.avg,self.sd,self.beta,self.intercept=[t.tensor(head[k],dtype=t.float32,device="cuda")
                       for k in ("mean","sd","beta","intercept")]

    def observe(self,name,j,history,shaping,cmd,x,raw,pol,q,v):
        check(j==self.idx%32 and self.seeds[len(self.pending)]==int(name),"policy order")
        self.pending.append((q,v,history.hist.transpose(0,1),history.last,shaping.held,cmd,x,raw,
                             pol.loc,pol.scale.expand_as(raw)))

    def spread(self,seed,adv):
        self.adv[int(seed)]=adv.std()

    def steps(self,seed):
        return self.count[int(seed)]

    def choose(self):
        check(len(self.pending)==self.width,"batch")
        j=self.idx%32
        if self.arm in ("fine","coarse","period","fixedrate"):
            votes=[0]*self.width
            if self.arm=="fixedrate":votes=[128]*self.width
        else:
            features=behavior.features(*(t.cat(parts,0) for parts in zip(*self.pending)))
            x=features.index_select(1,self.columns)
            z=((x-self.avg)/self.sd).clamp(-5,5)
            n=z.shape[1]
            pred=(self.intercept+z@self.beta[:n]+z.square()@self.beta[n:])[:,0]
            vote=pred>=self.threshold
            if self.arm in ("protected","offset"):
                vote|=(features[:,0]>0)|(features[:,1]>0)
            votes=vote.reshape(self.width,512).sum(1).tolist()
        self.pending.clear()
        if self.arm in ("protected","offset"):votes=[min(480,max(32,k)) for k in votes]
        if self.arm in ("fine","coarse","period"):
            fine=[self.arm=="fine" or self.arm=="period" and j%4==0]*self.width
        else:
            # Midpoints of the same 32 strata, in a coprime order. Decisions
            # never depend on another lane. Offset uses the learner ID only.
            fine=[v>=8+16*((13*j+(s%32 if self.arm=="offset" else 0))%32)
                  for s,v in zip(self.seeds,votes)]
        self.traces.append([votes,[int(x) for x in fine]])
        self.file.write(bytes([int(x) for x in fine]))
        for s,h in zip(self.seeds,fine):self.count[s]+=100 if h else 50
        self.idx+=1
        return fine

    def record(self,sim):
        pass

    def finish(self,update):
        check(len(self.traces)==32 and self.idx==32*update and set(self.adv)==set(self.seeds),"policy clock")
        stamps=self.traces;self.traces=[]
        sd=t.stack([self.adv[s] for s in self.seeds]).cpu().tolist()
        self.adv.clear()
        self.file.flush()
        return dict(update=update,choices=stamps,per_seed={s:512*self.steps(s) for s in self.seeds},
                    physical_steps=sum(self.count.values())*512,sd=sd)


class MultiRate(device.WorldPlant):
    """Lanes select a complete 20 ms operation. Stable grouping changes only execution order."""
    def __init__(self,n,cfg,mode):
        super().__init__(n,cfg,mode)
        self.high=self.graph
        self.orig=self.wp
        with wp.ScopedCapture() as low:
            for _ in range(5):self.mw.step(self.model,self.data)
        self.low=low.graph
        self.cache={}
        self.cfg=cfg
        self.lane_ids=t.arange(n,device="cuda").reshape(-1,512)
        self.resets=0
        self.split_calls=0

    def pool(self,n):
        if n not in self.cache:
            side=Plant(n,self.cfg)
            side.wp=Trace(side)
            side.high=side.graph
            with wp.ScopedCapture() as low:
                for _ in range(5):side.mw.step(side.model,side.data)
            side.low=low.graph
            self.cache[n]=(side,device.state(side))
        return self.cache[n]

    def reset(self,mask):
        self.resets+=1
        return super().reset(mask)

    @staticmethod
    def advance(p,h,actions,bias,down):
        p.model.opt.timestep.fill_(.0002 if h else .0004)
        p.graph=p.high if h else p.low
        return Plant.step(p,actions,bias,down)

    def execute(self,actions,bias,down,choices):
        if all(choices) or not any(choices):
            return self.advance(self,choices[0],actions,bias,down)
        self.split_calls+=1
        out=[]
        for flag in (True,False):
            indices=[j for j,h in enumerate(choices) if h==flag]
            ids=t.cat([self.lane_ids[j] for j in indices])
            p,states=self.pool(len(ids))
            device.copy_state(self.st,states,ids)
            result=self.advance(p,flag,actions.index_select(0,ids),bias.index_select(0,ids),down.index_select(0,ids))
            for key,v in self.st.items():v.index_copy_(0,ids,states[key])
            self.u.index_copy_(0,ids,p.u)
            self.wrench.index_copy_(0,ids,p.wrench)
            self.wp.tr.index_copy_(1,ids,p.wp.tr)
            self.wp.xy.index_copy_(1,ids,p.wp.xy)
            if not out:out=[r.new_empty(self.n) for r in result]
            for dst,val in zip(out,result):dst.index_copy_(0,ids,val)
        self.wp.i+=10
        return tuple(out)


def driver(variant):
    check(digest(trainer.__file__)==PIN,"source drift")
    # Adapt receipts only, so one learner's clock does not stand in for the whole batch.
    lane=inspect.getsource(trainer.lane_factory)
    source=inspect.getsource(trainer.train)
    def change(s,k,r):
        check(s.count(k)==1,k)
        return s.replace(k,r)
    lane=change(lane,"int(N*_schedule.world_steps)","int(N*_schedule.steps(seed))")
    source=change(source,"for y in pending.values():","for sid,y in pending.items():")
    source=change(source,'current["physical_steps"]','current["per_seed"][sid]')
    source=change(source,"class Plant(device.WorldPlant):","class Plant(MultiRate):")
    source=change(source,'schema="rf.behavior.train.v1"','schema="rf.speed20.train.v1"')
    source=change(source,"fields=FIELDS","fields=['choices','per_seed','sd']")
    source=change(source,'risk=digest(args.root/"models/local.json")','risk=digest(args.budget),speed_source=digest(args.program),variant=args.variant')
    source=change(source,'clocks=schedule.clock_checks,','clocks=schedule.clock_checks,splits=sim.split_calls,resets=sim.resets,')
    scope=dict(vars(trainer),Scheduler=Decision,MultiRate=MultiRate)
    exec(compile(lane+chr(10)+source,"<go2-work-accounting>","exec"),scope)
    return scope["train"]


def trial(root,name,mode,width,updates,variant,receipt=False):
    check(width in (1,8) and mode in MODES and variant in speed_solver.MODES,"mode")
    folder=root/"run"/name
    if not receipt:folder.mkdir(exist_ok=False)
    args=SimpleNamespace(root=root.parent/"behave18",out=folder,seeds=SEEDS[:width],arm=mode,updates=updates,
                         cohort=20,program=__file__,variant=variant,budget=root/"budget/heads.json")
    check(digest(args.budget)==load(root/"budget/schedule.json")["heads"],"head")
    old=trainer.fit.physics
    @contextmanager
    def physics(*a,**kw):
        with old(*a,**kw) as hooks,speed_solver.install(variant) as extra:
            yield hooks
    run=driver(variant)
    if not receipt:
        with patch.object(trainer.fit,"physics",physics):
            run(args)
    meta=load(folder/"run.json")
    check(meta["method"]==mode and meta["updates"]==updates and meta["seeds"]==args.seeds
          and meta["source"]["variant"]==variant and meta["source"]["risk"]==digest(args.budget),"run binding")
    rows=[json.loads(s) for s in (folder/"blocks.jsonl").read_bytes().splitlines()]
    end=load(folder/"complete.json")
    check(len(rows)==updates and end["masks"]==digest(folder/"masks.bin") and
          end["run"]==digest(folder/"run.json") and end["blocks"]==digest(folder/"blocks.jsonl"),"receipts")
    trace=np.array([r["choices"] for r in rows])
    high=trace[:,:,-1,:].sum(1)
    for j,s in enumerate(args.seeds):
        logs=[json.loads(l) for l in (folder/str(s)/"progress.jsonl").read_bytes().splitlines()]
        check(len(logs)==updates and all(r["physics_steps"]==512*50*(32*u+int(high[:u,j].sum())) and
            r["policy_decisions"]==16384*u and r["feedback_steps"]==163840*u and r["optimizer_steps"]==32*u
            for u,r in enumerate(logs,1)),"per-policy counters")
    clock=np.diff([0.]+[r["from_loop_s"] for r in rows])
    result=dict(name=name,mode=mode,variant=variant,updates=updates,width=width,seeds=args.seeds,choices=trace.tolist(),
        fine_pct=float(100*high.sum()/(32*width*updates)),high=high.tolist(),clock_s=clock.tolist(),
        ms_per_update_after_warmup=float(1000*clock[1:].mean()),substeps=rows[-1]["physical_steps"],
        actors=end["actors"],masks=end["masks"],clocks=end["clocks"],split_calls=end["splits"],reset_calls=end["resets"],
        counts=[r["counts"] for r in rows],pretrained=digest(args.budget),proof=digest(folder/"complete.json"),
        source=digest(__file__),training_source=meta["source"]["speed_source"],
        scope="short on-policy PPO engineering check; shared card; no qualification")
    save(root/"results"/(name+".json"),result)
    print("verified",name,result["fine_pct"],result["substeps"],result["split_calls"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("name");p.add_argument("mode",choices=MODES)
    p.add_argument("--lanes",type=int,default=8);p.add_argument("--updates",type=int,default=4)
    p.add_argument("--variant",default="fixed")
    p.add_argument("--receipt",action="store_true")
    a=p.parse_args()
    check(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS") and __debug__,"isolation")
    trial(a.root,a.name,a.mode,a.lanes,a.updates,a.variant,a.receipt)
