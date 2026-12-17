"""One independent timed Go2 cohort per process. Frozen PPO math, two physics graphs."""
from __future__ import annotations
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts")]
from robofidelity import rf_train as fit
from robofidelity import six
from robofidelity.rf_train import require,sha


def write(path,obj):
    tmp=path.with_suffix(".pending")
    tmp.write_text(json.dumps(obj,allow_nan=False,sort_keys=True)+"\n",encoding="utf8")
    tmp.replace(path)


def adapt(source):
    """Keep the verified numerical lane but own the provenance, clocks and budget."""
    def change(a,b):
        nonlocal source
        require(source.count(a)==1,"lane binding: "+a[:48])
        source=source.replace(a,b)
    start=source.index("    wrapper=sha(WRAPPER)")
    end=source.index("    use_bonus=",start)
    source=source[:start]+"""    wrapper=backend
    protocol=dict(project="RoboFidelity-six-v1",P08_treatment=actual,updates=updates,
                  method=_schedule.arm,cohort=_schedule.cohort,seed=seed,
                  training_worlds=N,feedback_ms=2,decision_ms=20)
"""+source[end:]
    start=source.index("    spec = dict(")
    end=source.index("    def observe(cmd):",start)
    source=source[:start]+"""    start = dict(id=out.name,seed=seed,arm=arm,protocol=protocol,
                 initial_sha256=initial_weights,initial_state_sha256=digest(q,v),
                 schedule_sha256=digest(plan),driver=backend,source_files=gate,
                 optimizer_start=0,at=now())
    save(out/'start.json',start)

"""+source[end:]
    change("                previous.copy_(v[:,3:6])",
           """                _risk.observe(out.name,j,history,shaping,cmd,x,raw,pol,trunk,prior_done if j else None)
                previous.copy_(v[:,3:6])""")
    change("physics_steps=decisions*100","physics_steps=N*_schedule.world_steps")
    change("        print(json.dumps(row,allow_nan=False),flush=True)","        _completed(out,update,row)")
    return source


def make_lane(vm, report, risk, schedule, completed):
    # Reuse only the pinned pre/post and minibatch transformations.
    # Return the generated lane before its final compilation to adapt metadata.
    builder=inspect.getsource(vm._make_lane)
    marker="    exec(compile(src,"
    require(builder.count(marker)==1,"V3 transform drift")
    scope=dict(vars(vm))
    exec(compile(builder.split(marker)[0]+"    return src,ns\n","<rf-six-v3-transform>","exec"),scope)
    src,ns=scope["_make_lane"](report)
    src=adapt(src)
    ns.update(_risk=risk,_schedule=schedule,_completed=completed)
    exec(compile(src,"<rf-six-lane>","exec"),ns)
    return ns["_lane"],hashlib.sha256(src.encode()).hexdigest()


def device_job(args, origin):
    import torch,warp as wp,mujoco as mj,mujoco_warp as mw
    from p02x import gpu
    from p03.cmd_common import Plant
    from p07.objectives import Trace
    from p08 import v3_many as vm
    require((mj.__version__,mw.__version__,wp.__version__)==("4.0.0","4.0.0","1.20.0"),"stack")
    torch.set_num_threads(1)
    wp.config.quiet=True
    wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    base=ROOT/"assets/go2"
    cfg,info=fit.inputs(base)
    arm=args.arm
    out=args.out
    width=len(args.seeds)
    now=time.perf_counter
    start_cal=now()
    cal=six.calibration() if arm=="learning" else None
    calibration_s=now()-start_cal
    schedule=six.Scheduler(arm,args.cohort)
    report=vm.Report(True,True,False)
    done=[]
    clock_checks=[]
    t0=None

    def completed(folder,u,row):
        done.append((folder.name,row))
        if len(done)<width:
            return
        require(schedule.index==u*32 and schedule.fine==u*six.quota(arm),"quota drift")
        require(len({f for f,_ in done})==width,"duplicate learner")
        require(all(r["update"]==u and r["optimizer_steps"]==u*32 and
                    r["policy_decisions"]==16384*u and r["feedback_steps"]==163840*u and
                    r["physics_steps"]==schedule.world_steps*512 for _,r in done),"clocks")
        rec=dict(update=u,from_process_s=now()-origin,from_loop_s=now()-t0,
                 physics_per_lane=schedule.world_steps*512,block=schedule.blocks[-1],
                 counts={f:r["counts"] for f,r in done},
                 checkpoint={f:r["checkpoint"]["sha256"] for f,r in done if "checkpoint" in r})
        with (out/"blocks.jsonl").open("a",encoding="utf8") as stream:
            stream.write(json.dumps(rec,allow_nan=False)+"\n")
            stream.flush()
            os.fsync(stream.fileno())
        write(out/"live.json",rec)
        print(arm,u,round(rec["from_loop_s"],3),rec["block"]["fine"],
              "falls",sum(r["counts"]["falls"] for _,r in done),flush=True)
        done.clear()

    class BudgetPlant(Plant):
        def __init__(self,n,cfg):
            super().__init__(n,cfg)
            self.high=self.graph
            with wp.ScopedCapture() as graph:
                for _ in range(5):
                    self.mw.step(self.model,self.data)
            self.low=graph.graph

        def step(self,a,bias,down):
            high=schedule.take(risk.read(width))
            self.model.opt.timestep.fill_(.0002 if high else .0004)
            self.graph=self.high if high else self.low
            check_clock=schedule.index in (1,32,160,320,352,16384)
            if check_clock:
                before=wp.to_torch(self.data.time).clone()
            result=super().step(a,bias,down)
            if check_clock:
                err=float((wp.to_torch(self.data.time)-before-.02).abs().max())
                require(err<.00006,"physical time drift")
                clock_checks.append([schedule.index,high,err])
            return result

    with fit.physics(gpu,base,"fixed") as calls:
        sim=BudgetPlant(512*width,cfg)
        sim.wp=Trace(sim)
        risk=six.Risk(arm,cal)
        make,learner=make_lane(vm,report,risk,schedule,completed)
        info.update(source=sha(__file__),rule=sha(six.__file__),learner=learner,
                    observation="training-only contact history; identical policy inputs")
        specs=dict(schema="rf.six.v1",method=arm,seeds=args.seeds,updates=args.updates,
                   cohort=args.cohort,worlds=sim.n,source=info,calibration=cal,
                   calibration_s=calibration_s,device=torch.cuda.get_device_name(0),
                   torch=str(torch.__version__),cuda=torch.version.cuda,warp=wp.__version__,
                   mj=mj.__version__,mjwarp=mw.__version__,start=time.time())
        write(out/"run.json",specs)
        sim.vector_traces=[]
        lanes=[]
        for i,seed in enumerate(args.seeds):
            path=out/str(seed)
            path.mkdir()
            sl=slice(i*512,(i+1)*512)
            tr=sim.wp if width==1 else SimpleNamespace(
                tr=torch.empty_like(sim.wp.tr[:,sl],memory_format=torch.contiguous_format),
                xy=torch.empty_like(sim.wp.xy[:,sl],memory_format=torch.contiguous_format))
            sim.vector_traces.append(tr)
            local=SimpleNamespace(q=sim.q[sl],v=sim.v[sl],u=sim.u[sl],neutral=sim.neutral,
                                  scale=sim.scale,q0=sim.q0,wp=tr)
            lanes.append(make(path,info["source"],"coupled",seed,local,cfg,info,args.updates,False,info["source"]))
        t0=now()
        receipts,secs=vm._coordinator()(sim,lanes,args.updates,32)
        require(sim.wp.i==320*args.updates and len(receipts)==width and not done,"incomplete wave")
    for seed,record in zip(args.seeds,receipts,strict=True):
        require(record["seed"]==seed and record["status"]==("trained" if args.updates==512 else "probe"),"lane")
        write(out/str(seed)/"result.json",record)
    summary=dict(**specs,run_sha=sha(out/"run.json"),blocks_sha=sha(out/"blocks.jsonl"),
                 physics_hooks=calls,clock_checks=clock_checks,graphs=report.stats(),
                 loop_s=secs,full_s=now()-origin,actors={r["seed"]:r["actor_hash"] for r in receipts},
                 log_sha={s:sha(out/str(s)/"progress.jsonl") for s in args.seeds},
                 peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
    write(out/"complete.json",summary)
    print("completed",arm,args.seeds,args.updates,summary["actors"],flush=True)


if __name__=="__main__":
    start=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm",choices=six.ARMS,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=six.SEEDS)
    p.add_argument("--cohort",type=int,default=0)
    p.add_argument("--updates",type=int,default=512)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    require(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent only")
    require(1<=args.updates<=512 and len(args.seeds) in (1,2,4,8) and
            len(set(args.seeds))==len(args.seeds) and all(0<s<2**31 for s in args.seeds),"bad cohort")
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        device_job(args,start)
    except BaseException:
        (args.out/"failure.txt").write_text(traceback.format_exc())
        raise
