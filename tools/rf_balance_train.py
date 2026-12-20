"""Install a private allocator in a fresh Go2 process; frozen training math is shared."""
import argparse
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import traceback
import torch as t

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_behavior_train as parent
from tools.rf_world_state import load,digest,check,save
from robofidelity import balance20 as b

ORIGINAL=parent.signatures


def signatures():
    return dict(ORIGINAL(),balance=digest(__file__),selector=digest(b.__file__))


class Allocator(parent.Scheduler):
    def __init__(self,args,model):
        super().__init__(args,model)
        self.allocation=self.arm.split("_")[-1]
        decision=load(args.root/"models/decision.json")
        check(decision["code"]==digest(b.__file__) and not set(self.seeds)&set(decision["trained"]),"selector identity")
        part="phys" if self.allocation=="phys" else "whole"
        self.models=[b.tensors(decision["selectors"][self.axis+str(u)][part],"cuda") for u in (128,384)]
        self.data=t.empty((32,self.width,len(b.EXTRA)),device="cuda")
        self.ordinary=t.zeros_like(self.buffer)
        self.control=t.full((self.width,1),2,device="cuda",dtype=t.int64)
        self.previous=None

    @t.no_grad()
    def choose(self):
        j=self.idx%32
        _=super().choose()
        x,y,task,event,chosen,legacy=self.info
        width=self.width
        view=lambda a:a.reshape(width,512)
        e=view(event)
        jitter=self.noise[j]
        trained=self.models[int(self.idx>256*32)]
        score=view(b.predict(x,trained)[:,int(self.allocation=="tail")])
        if self.arm in b.LEGACY:
            protected=chosen&(e>0) if self.allocation in ("guard","event") else t.zeros_like(chosen)
            directed=chosen&~protected if self.allocation in ("guard","td") else t.zeros_like(chosen)
            uniform=chosen&~protected&~directed if self.allocation in ("event","random") else t.zeros_like(chosen)
        else:
            protected,directed,uniform=b.allocate(e,score,jitter,self.allocation,self.control)
            chosen.copy_(protected|directed|uniform)
            self.info=(x,y,task,event,chosen,score)
            self.events[:,j].copy_(score)
        self.ordinary[j].copy_(chosen&(e==0))
        avg=lambda a:view(a).float().mean(1)
        stats=[avg(e>0),protected.sum(1),directed.sum(1),uniform.sum(1),
               avg(chosen&(e==0)),avg(score*(e==0)),avg(score),avg((e>0)&~chosen),
               score.std(1),avg(1-x[:,17]),avg(x[:,34]),avg(x[:,33]),avg(x[:,18]),avg(x[:,15]),avg(e==2)]
        self.data[j].copy_(t.stack(stats,1))
        return chosen.flatten()

    def finish(self,update):
        row=super().finish(update)
        values=self.data.mean(0)
        touched=self.ordinary.any(0).float().mean(1,keepdim=True)
        swaps=values[:,-1:]
        # Response is based on the previous completed rollout, never a future outcome.
        if self.previous is None:self.previous=swaps.clone()
        weak=(swaps<.5*self.previous)|(touched<.75)
        strong=(swaps>=self.previous)&(touched>.90)
        self.control=t.where(weak,1,t.where(strong,3,2)).long()
        self.previous=.90*self.previous+.10*swaps
        row["balance"]=t.cat([values,touched,self.control],1).cpu().tolist()
        return row


def run(root,wave,probe=False,solo=False):
    if probe:
        arm=wave
        spec=dict(arm=arm,seeds=list(range(957001,957009)),cohort=0)
        if solo:spec["seeds"]=spec["seeds"][:1]
        dest=root/"checks"/(wave+("-solo" if solo else ""))
    else:
        plan=load(root/"design.json")
        spec=plan["waves"][wave]
        dest=root/"run"/wave
        check(plan["programs"]["tools/rf_balance_train.py"]==digest(__file__)
              and digest(root/"models/decision.json")==plan["forecast"],"identity")
    check(spec["arm"] in b.GRID and spec["seeds"] and len(set(spec["seeds"]))==len(spec["seeds"]),"arm")
    check(probe or len(spec["seeds"])==8,"lanes")
    dest.mkdir(exist_ok=False)
    args=SimpleNamespace(**spec,root=root,out=dest,updates=4 if probe else 512)
    try:
        with patch.object(parent,"signatures",signatures),patch.object(parent,"Scheduler",Allocator):
            parent.train(args)
    except BaseException:
        (dest/"failure.txt").write_text(traceback.format_exc())
        raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path);p.add_argument("wave")
    p.add_argument("--probe",action="store_true");p.add_argument("--solo",action="store_true")
    opts=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolation")
    run(opts.root.resolve(),opts.wave,opts.probe,opts.solo)
