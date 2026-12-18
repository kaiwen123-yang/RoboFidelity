"""GPU full-scale Go2 study. Only the numerical allocation and training telemetry are new."""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
import traceback
from types import FunctionType,SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
import numpy as np
import torch as t
from robofidelity import behavior as rules,rf_train as fit,six
from tools import rf_six_train as parent,rf_behavior_gpu as device
from tools.rf_world_state import check,save,digest,load
from p08 import v3_many as vm

SCRIPT="e2fd716ebdf50aded9c1903f716cb066c7c689c62de0f3e30e9304a9dda56982"
PLANT="019c37403ecedca23ad17b1678d898d70202333b1cf21e9a5a9be27ed0f30cd2"
FIELDS=("move_risk","stop_risk","restart_risk","stability_risk","contact_risk","td_risk",
        "value_risk","adv_risk","clip_risk","action_risk","event_rate","stop_rate","cue_rate","noise_radius",
        "tilt","predicted_task","selected_task","activation","selected_activation","risk_gain","adv_sd")
PROBES=("same_high","same_low","same_strict")


def signatures():
    return {k:digest(v) for k,v in dict(driver=__file__,gpu=device.__file__,rule=rules.__file__,
               parent=parent.__file__,coordinator=vm.__file__,physics=fit.__file__,prior=six.__file__).items()}


class Scheduler:
    def __init__(self,args,model):
        self.arm=args.arm
        self.cohort=args.cohort
        self.seeds=tuple(args.seeds)
        self.width=len(self.seeds)
        self.queue=[]
        self.idx=0
        self.world_steps=0
        self.mode=dict(same_high="repack",same_low="repack_low",same_strict="tolerance").get(self.arm)
        if self.mode is None:self.mode=rules.mode(self.arm)
        self.axis="L" if self.mode in ("split","L","repack_low") else "N"
        self.rule=self.arm.split("_",1)[1] if self.arm in rules.ARMS and "_" in self.arm else "random"
        self.model=rules.parameters(model["models"][self.axis],"cuda")
        self.clock_checks=[]
        self.rng=[t.Generator(device="cuda").manual_seed(7187169+s) for s in self.seeds]
        self.sigma=t.ones((self.width,1),device="cuda")
        self.adv={}
        self.count=512 if self.mode in ("H","repack") or self.arm=="same_strict" else 0 if self.mode in ("L","N","repack_low") else 128
        self.buffer=t.empty((32,self.width,512),dtype=t.bool,device="cuda")
        self.telemetry=t.empty((32,self.width,len(FIELDS)-1),device="cuda")
        self.signals=t.empty((self.width,32,512),device="cuda")
        self.events=t.empty_like(self.signals)
        self.stopwatch=0.
        self.out=args.out
        self.file=(self.out/"masks.bin").open("xb")

    def observe(self,name,j,history,shaping,cmd,x,raw,pol,q,v):
        check(j==self.idx%32 and int(name)==self.seeds[len(self.queue)],"lane order")
        self.queue.append((q,v,history.hist.transpose(0,1),history.last,shaping.held,cmd,x,raw,
                           pol.loc,pol.scale.expand_as(raw)))

    def spread(self,seed,adv):
        self.adv[int(seed)]=adv.std()

    def choose(self):
        j=self.idx%32
        check(len(self.queue)==self.width,"partial batch")
        if j==0:
            self.noise=t.stack([t.rand((32,512),device="cuda",generator=g) for g in self.rng],1)
        values=[t.cat(v) for v in zip(*self.queue)]
        self.queue.clear()
        x=rules.features(*values)
        y,task,learn,event,td=rules.infer(x,self.model)
        risk=rules.priority(self.rule,*[z.view(self.width,512) for z in (task,learn,event,td)],self.sigma,self.noise[j])
        self.events[:,j].copy_(risk)
        chosen=self.buffer[j]
        # A separate permutation and quota per learner. IDs never leave that learner's segment.
        if self.mode in ("split","repack","repack_low") or self.mode=="tolerance" and self.arm!="same_strict":
            chosen.zero_()
            chosen.scatter_(1,t.argsort(risk,dim=1,descending=True,stable=True)[:,:128],True)
        else:chosen.fill_(self.count==512)
        self.cmd=values[5]
        self.info=(x,y,task,event,chosen,risk)
        self.idx+=1
        if self.mode=="L" or self.mode=="repack_low":delta=50
        elif self.mode=="split":delta=62.5
        else:delta=100
        self.world_steps+=delta
        return chosen.flatten()

    def record(self,plant):
        x,y,task,event,chosen,risk=self.info
        j=(self.idx-1)%32
        speed=plant.v[:,:2].norm(dim=1)
        motion=t.where(self.cmd[:,0]==0,speed>.05,speed<.5*self.cmd[:,0])
        upright=1.-2*(plant.q[:,4].square()+plant.q[:,5].square())
        danger=motion|(upright<.8)|(plant.q[:,2]<.18)
        self.signals[:,j].copy_(danger.view(self.width,512))
        def avg(v):return v.reshape(self.width,512).float().mean(1)
        def selected(v):return (chosen*v.reshape(self.width,512)).float().sum(1)/chosen.sum(1).clamp_min(1)
        metrics=t.stack([avg(event>0),avg(x[:,3]),avg(x[:,8]),avg(x[:,23]),avg(1-x[:,17]),avg(task),
                         selected(task),avg(danger),selected(danger),avg(risk)],1)
        self.telemetry[j].copy_(t.cat([y[:,0].view(self.width,512,-1).mean(1),metrics],1))

    def finish(self,update):
        check(self.idx==update*32 and set(self.adv)==set(self.seeds),"iteration")
        self.sigma=t.stack([self.adv[s] for s in self.seeds])[:,None].detach()
        self.adv.clear()
        # Signal timing is prospective. Summaries of the actual action are stored separately from risk.
        arr=t.cat([self.telemetry.mean(0),self.sigma],1).cpu().numpy()
        check(np.isfinite(arr).all() and arr.shape==(self.width,len(FIELDS)),"invalid signals")
        mask=self.buffer.cpu().numpy()
        quota=128 if self.mode in ("repack","repack_low") else self.count
        check((mask.sum(2)==quota).all(),"cross-policy budget")
        packed=np.packbits(mask,axis=2).tobytes()
        self.file.write(packed);self.file.flush()
        return dict(update=update,mask=hashlib.sha256(packed).hexdigest(),quota=quota,
           physical_steps=int(self.world_steps*512),stats=arr.tolist())


def lane_factory(schedule,report,completed):
    def adapt(src):
        result=parent.adapt(src)
        for a,b in [('RoboFidelity-six-v1','RoboFidelity-behavior-v1'),
             ('_risk.observe(out.name,j,history,shaping,cmd,x,raw,pol,trunk,prior_done if j else None)',
              '_risk.observe(out.name,j,history,shaping,cmd,x,raw,pol,q,v)'),
             ('            adv = values-old\n','            adv = values-old\n            _risk.spread(seed,adv)\n'),
             ('physics_steps=N*_schedule.world_steps','physics_steps=int(N*_schedule.world_steps)')]:
            check(result.count(a)==1,"adapter drift "+a)
            result=result.replace(a,b)
        return result
    build=FunctionType(parent.make_lane.__code__,dict(vars(parent),adapt=adapt))
    return build(vm,report,schedule,schedule,completed)


def train(args):
    begin=time.perf_counter()
    import warp as wp,mujoco,mujoco_warp
    from p02x import gpu
    check((mujoco.__version__,mujoco_warp.__version__,wp.__version__)==("4.0.0","4.0.0","1.20.0"),"backend")
    pins=signatures()
    check(pins["parent"]==SCRIPT and pins["coordinator"]==PLANT,"frozen backend")
    t.set_num_threads(1)
    wp.config.quiet=True
    wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    base=ROOT/"assets/go2"
    cfg,info=fit.inputs(base)
    check((cfg["minibatch"],cfg["epochs"],cfg["rollout"])==(2048,4,32),"PPO size")
    model=load(args.root/"models/local.json")
    check(model["features"]==pins["rule"] and model["trained"]==[8441,8442,8443,8444],"frozen predictor")
    report=vm.Report(True,True,False)
    seeds=args.seeds
    pending={}
    rows=args.out/"blocks.jsonl"
    def completed(folder,u,data):
        pending[int(folder.name)]=data
        if len(pending)!=len(seeds):return
        current=schedule.finish(u)
        for y in pending.values():
            check(y["update"]==u and y["optimizer_steps"]==u*32 and y["policy_decisions"]==u*16384
                  and y["physics_steps"]==current["physical_steps"] and y["feedback_steps"]==u*163840,"clocks")
        current.update(from_process_s=time.perf_counter()-begin,from_loop_s=time.perf_counter()-loop,
                       counts={s:pending[s]["counts"] for s in seeds},
                       checkpoint={s:r["checkpoint"]["sha256"] for s,r in pending.items() if "checkpoint" in r})
        with rows.open("a",encoding="utf8") as f:
            f.write(json.dumps(current,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
        parent.write(args.out/"live.json",current)
        print(args.arm,u,round(current["from_loop_s"],3),sum(r["counts"]["falls"] for r in pending.values()),flush=True)
        pending.clear()

    with fit.physics(gpu,base,"fixed") as hooks:
        schedule=Scheduler(args,model)
        class Plant(device.WorldPlant):
            def step(self,actions,bias,down):
                sel=schedule.choose()
                tick=schedule.idx
                measure=tick in (1,32,160,320,352,4096,8192,12288,16384)
                if measure:before=self.st["time"].clone()
                result=self.execute(actions,bias,down,sel)
                schedule.record(self)
                if measure:
                    err=float((self.st["time"]-before-.02).abs().max())
                    check(err<.00006,"physical time")
                    schedule.clock_checks.append([tick,err])
                return result
        sim=Plant(512*len(seeds),cfg,schedule.mode)
        make,learner=lane_factory(schedule,report,completed)
        info.update(source=pins["driver"],rule=pins["rule"],learner=learner,backend=pins,
                     risk=digest(args.root/"models/local.json"))
        meta=dict(schema="rf.behavior.train.v1",source=info,seeds=seeds,method=args.arm,updates=args.updates,
                  cohort=args.cohort,mode=sim.mode,fields=FIELDS,worlds=sim.n,started=time.time(),
                  device=t.cuda.get_device_name(0),torch=str(t.__version__),mujoco=mujoco.__version__,
                  mjwarp=mujoco_warp.__version__,warp=wp.__version__,cuda=t.version.cuda)
        parent.write(args.out/"run.json",meta)
        sim.vector_traces=[]
        lanes=[]
        for i,s in enumerate(seeds):
            path=args.out/str(s);path.mkdir()
            sl=slice(i*512,i*512+512)
            trace=sim.wp if len(seeds)==1 else SimpleNamespace(
                   tr=t.empty_like(sim.wp.tr[:,sl],memory_format=t.contiguous_format),
                   xy=t.empty_like(sim.wp.xy[:,sl],memory_format=t.contiguous_format))
            sim.vector_traces.append(trace)
            local=SimpleNamespace(q=sim.q[sl],v=sim.v[sl],u=sim.u[sl],neutral=sim.neutral,
                                  scale=sim.scale,q0=sim.q0,wp=trace)
            lanes.append(make(path,info["source"],"coupled",s,local,cfg,info,args.updates,False,info["source"]))
        loop=time.perf_counter()
        receipts,seconds=vm._coordinator()(sim,lanes,args.updates,32)
        check(sim.wp.i==320*args.updates and not pending,"incomplete")
        schedule.file.close()
    for s,r in zip(seeds,receipts,strict=True):
        check(r["seed"]==s and r["status"]==("trained" if args.updates==512 else "probe"),"status")
        parent.write(args.out/str(s)/"result.json",r)
    save(args.out/"complete.json",dict(run=digest(args.out/"run.json"),blocks=digest(rows),
        masks=digest(args.out/"masks.bin"),actors={r["seed"]:r["actor_hash"] for r in receipts},
        logs={s:digest(args.out/str(s)/"progress.jsonl") for s in seeds},physics_hooks=hooks,
        clocks=schedule.clock_checks,graphs=report.stats(),loop_s=seconds,internal_s=time.perf_counter()-begin,
        peak_mib=t.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=(*rules.ARMS,*PROBES))
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,required=True)
    p.add_argument("--cohort",type=int,default=0)
    p.add_argument("--updates",type=int,choices=(2,4,12,512),default=512)
    a=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"standalone")
    check(len(set(a.seeds))==len(a.seeds) and len(a.seeds) in (1,8),"cohort")
    check(a.updates!=512 or (len(a.seeds)==8 and a.arm in rules.ARMS),"formal")
    a.out.mkdir(exist_ok=False,parents=True)
    try:train(a)
    except BaseException:
        (a.out/"failure.txt").write_text(traceback.format_exc())
        raise
