"""Two consecutive E12 snapshots. Overlap only CPU scoring with the next independent GPU rollout."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
import gc
import hashlib
import os
from pathlib import Path
import time
from unittest.mock import patch

from tools import rf_e26 as original, rf_wide_eval as api, rf_worker23, rf_prefix27 as prefix
from tools.rf_pool import read,write,check,sha
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
INPUTS={"v3":("dense27","V24"),"signal":("anchor30","signal")}
STEPS=(448,512)
FIELDS=("qpos","qvel","ctrl","fz","torque","normalized_actor","warning")


def design(witness):
    tasks={}
    for idx,name in enumerate(INPUTS):
        for mode in (("serial","overlap") if not idx else ("overlap","serial")):
            tasks[f"{name}-{mode}"]=dict(kind="measure",python="py40",source=name,mode=mode,
                                         evidence=witness[name],points=list(STEPS))
    tasks["report"]=dict(kind="report",cpu=True,after=list(tasks))
    return tasks


def evidence(root,name):
    batch,arm=INPUTS[name]
    source=root.parent/batch
    tr=receipt(source,arm)
    check(tr["plan"]==read(source/"lanes-complete.json")["plan"]==sha(source/"plan.json"),"prior run")
    panels={}
    for u in STEPS:
        key=f"{arm}-u{u}"
        r=receipt(source,key)
        rel=f"runs/{key}/"+("group0-rows.json" if name=="v3" else "scores-rows.json")
        digest=sha(source/rel)
        check(digest==(r["recorded"][0]["raw"] if name=="v3" else r["raw"]),"frozen reference")
        panels[str(u)]=dict(path=rel,digest=digest)
    return dict(plan_hash=tr["plan"],train=sha(source/f"receipts/{arm}.json"),
                panels=panels,seeds=tr["job"]["seeds"])


def jobs(root):
    ref=root.parent/"exam28"
    prior=receipt(ref,"report")
    check(len(prior["savings"])==10 and min(prior["savings"].values())>0 and
          len(prior["measures"])==50,"earlier grouping evidence")
    for path in ("tools/rf_e26.py","tools/rf_prefix27.py","robofidelity/fork27.py","tools/rf_six_evaluate.py"):
        check(sha(ROOT/path)==sha(ref/"repo"/path),"changed reference")
    return design({k:evidence(root,k) for k in INPUTS})


def host_budget(needed,current,inactive,limit):
    """Only inactive file cache is discounted. Leave 20 GiB for score workspaces and other workers."""
    reserve=20*1024**3
    check(0<=inactive<=current and needed>0 and limit>0,"memory accounting")
    headroom=limit-current+inactive
    return dict(bytes=needed,current=current,inactive_file=inactive,limit=limit,
                headroom=headroom,reserve=reserve,enough=needed+reserve<=headroom)


def snapshot(recorded):
    """One host snapshot at a time. Never spill recording tensors to storage."""
    rows,signals,requests,seen,limits,elapsed=recorded
    tensors=[*rows.values(),*signals.values(),requests,seen]
    need=sum(t.numel()*t.element_size() for t in tensors)
    path=Path("/sys/fs/cgroup")
    current=int((path/"memory.current").read_text())
    maximum=int((path/"memory.max").read_text())
    cache=dict(v.split() for v in (path/"memory.stat").read_text().splitlines())
    budget=host_budget(need,current,int(cache["inactive_file"]),maximum)
    if not budget["enough"]:
        return None,budget
    def materialize(x):
        v=x.detach().cpu()
        check(v.device.type=="cpu" and tuple(v.shape)==tuple(x.shape) and v.dtype==x.dtype,"host copy")
        return v
    return ({k:materialize(x) for k,x in rows.items()},
            {k:materialize(x) for k,x in signals.items()},
            materialize(requests),materialize(seen),limits,elapsed),budget


def scoring(recorded,meta,extract,matrices,cfg,folder,u,t0,detail):
    from tools import rf_six_evaluate as judge
    from tools.rf_six_report import qualify_row
    tic=time.perf_counter()
    def evaluate(i):
        entry=meta[i]
        label=entry["panel"]
        x,native,diag=extract[label](recorded,i,matrices[label],cfg)
        perf,_=judge.compact(x,native)
        hashes={k:hashlib.sha256(native[k]).hexdigest() for k in FIELDS}
        row=dict(**entry,**diag,**perf,hashes=hashes)
        qualify_row(row)
        return row
    with ThreadPoolExecutor(max_workers=original.CPU_WORKERS) as workers:
        rows=list(workers.map(evaluate,range(72)))
    payload=dict(rows=rows,matrix=judge.PANELS,physical=detail,worlds=27648,
                 physics_steps=detail["world_actions"]*100,logical_physics_steps=27648*60000,
                 mjwarp="4.0.0",solver="fixed",steps=0)
    sums=api.reduce(payload)
    check(len(sums)==24 and all(v["update"]==u for v in sums),"exam cardinality")
    f=folder/f"u{u}-rows.json"
    write(f,payload)
    write(folder/f"u{u}.json",dict(rows=sums,raw=sha(f)))
    returned=time.perf_counter()
    return dict(update=u,score_start=tic-t0,returned=returned-t0,scoring_s=returned-tic,
                panel_sha=sha(f),qualified=sum(v["qualified"] for v in sums))


def compare(value,ref):
    """Do not accept matching totals in place of all seven physical and behavior digests."""
    def aligned(data):
        by_key={(r["seed"],r["update"],r["panel"]):r for r in data}
        check(len(data)==len(by_key)==72 and all(set(v["hashes"])==set(FIELDS) for v in data),
              "missing or duplicate actors")
        return by_key
    a,b=aligned(value),aligned(ref)
    check(a.keys()==b.keys(),"same cases")
    delta=sorted(k for k in a if a[k]!=b[k])
    first=None
    if delta:
        x,y=a[delta[0]],b[delta[0]]
        first=dict(key=list(delta[0]),fields=[f for f in sorted(set(x)|set(y)) if x.get(f)!=y.get(f)],
                   channels=[f for f in FIELDS if x["hashes"][f]!=y["hashes"][f]])
    return dict(matched=72-len(delta),first=first)


def measure_pair(root,folder,j):
    import numpy as np
    import torch as t
    import mujoco,mujoco_warp,warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    from tools import rf_six_evaluate as judge
    check((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0"),
          "judge stack")
    name=j["source"]
    source=j["evidence"]
    check(source==evidence(root,name) and tuple(j["points"])==STEPS and
          sha(Path(judge.__file__))==api.PIN,"pinned inputs")
    t.set_num_threads(1)
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    base=ROOT/"assets/go2"
    ev=judge.ev
    folder_name,key=INPUTS[name]
    run=root.parent/folder_name/"runs"/key/"workers"
    loader=rf_worker23.policies if name=="v3" else api.policies
    mode=j["mode"]
    check(mode in ("serial","overlap"),"execution mode")
    t0=time.perf_counter()
    prefix.verify_inputs()
    cfg,_=ev.inputs(base)
    extract=judge.extractors()
    panels=[]
    device=[]
    pending=None
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"),ev.physics(gpu,base,"fixed") as calls, \
            ThreadPoolExecutor(max_workers=1) as pipeline:
        # Import while the native XML mapping is in scope. Scoring itself is a pure CPU function of
        # recorded tensors. Never patch the global model class while a new GPU scene is being built.
        with ev.model_paths(gpu,base):
            from p04.e12_score import exchanges
            check(callable(exchanges),"E12 scoring")
        matrices={k:schedule(k) for k in judge.PANELS}
        labels=[p for p in judge.PANELS for _ in source["seeds"]]
        def tiled(matrix,n):
            check(n==len(labels)==72,"24 actors")
            return {k:np.concatenate([matrices[label][k] for label in labels],axis=-1) for k in matrix}
        for u in STEPS:
            begin=time.perf_counter()
            models=loader(run,[(s,u) for s in source["seeds"]])
            trials=[(dict(m,panel=label),state) for label in judge.PANELS for m,state in models]
            meta=[r for r,_ in trials]
            detail={}
            with patch.object(ev,"tiled",tiled),patch.object(ev,"runner",original.wrap(ev.runner)):
                data=prefix.fork27.rollout("group",detail,cfg,trials,matrices["straight"])
            t.cuda.synchronize()
            finish=time.perf_counter()
            check(detail["world_actions"]==prefix.book.budget("group")["work"],"prefix coverage")
            if pending is not None:
                panels.append(pending.result())
                pending=None
                gc.collect()
            mark=time.perf_counter()
            budget=None
            if mode=="overlap" and u!=STEPS[-1]:
                host,budget=snapshot(data)
                if host is None:
                    return dict(eligible=False,reason="insufficient host memory",host=budget)
                pending=pipeline.submit(scoring,host,meta,extract,matrices,cfg,folder,u,t0,detail)
                del host
            else:
                panels.append(scoring(data,meta,extract,matrices,cfg,folder,u,t0,detail))
            device.append(dict(step=u,start=begin-t0,completed=finish-t0,gpu_stage_s=finish-begin,
                               loop_s=data[-1],handoff_s=time.perf_counter()-mark if budget else 0.,
                               host=budget,physical=detail))
            del data,trials,models
            gc.collect()
            t.cuda.empty_cache()
            print(name,mode,u,round(time.perf_counter()-t0,3),flush=True)
    elapsed=time.perf_counter()-t0
    check(pending is None and [q["update"] for q in panels]==list(STEPS)
          and panels[0]["returned"]<panels[1]["returned"],"independent order")
    tests=[]
    for step,r in zip(STEPS,panels,strict=True):
        expected=source["panels"][str(step)]
        ref=root.parent/folder_name/expected["path"]
        f=folder/f"u{step}-rows.json"
        check(sha(f)==r["panel_sha"] and sha(ref)==expected["digest"],"frozen data")
        tests.append(compare(read(f)["rows"],read(ref)["rows"]))
    concurrent=max(0.,min(panels[0]["returned"],device[1]["completed"])-
                     max(panels[0]["score_start"],device[1]["start"]))
    return dict(eligible=all(r["matched"]==72 for r in tests),comparisons=tests,device=device,
                panels=panels,clock_s=elapsed,overlapped_stage_s=concurrent,hooks=calls,
                scope="Measured E12 process window only. No training-speed credit.")


def measure(root,folder,j):
    if j["kind"]=="measure":
        return measure_pair(root,folder,j)
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    comparisons={}
    for key in INPUTS:
        names=[key+"-"+m for m in ("serial","overlap")]
        if all(states[k]=="done" for k in names):
            a,b=[receipt(root,k) for k in names]
            comparisons[key]=dict(serial_s=a["clock_s"],pipelined_s=b["clock_s"],
                first_panel_s=[z["panels"][0]["returned"] for z in (a,b)],
                saving=1-b["clock_s"]/a["clock_s"],concurrent_s=b["overlapped_stage_s"])
    result=dict(eligible=len(comparisons)==len(INPUTS),states=states,compared=comparisons,formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
