"""Disjoint stream timings on a fresh short PPO run, validated against registered probe actors."""
from collections import Counter
from contextlib import ExitStack
import functools
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
import torch as t
import warp as wp
from tools.rf_world_state import digest,load,check,save
from tools import rf_balance_train as train
from p07.objectives import Trace
from p08 import v2_graph,v3_many


def instrument(coordinator,log):
    def timed(sim,lanes,updates,rollout):
        nonlocal log
        check(updates==4 and rollout==32 and sim.n==4096,"workload")
        stack=["other"]
        points=[]
        def mark(tag):
            e=t.cuda.Event(enable_timing=True)
            e.record()
            points.append((tag,e,time.perf_counter_ns()))
        def wrap(fn,tag):
            @functools.wraps(fn)
            def call(*a,**kw):
                key=tag(*a) if callable(tag) else tag
                stack.append(key);mark(key)
                try:return fn(*a,**kw)
                finally:
                    stack.pop()
                    mark(stack[-1])
                    if key=="ledger":mark("boundary")
            return call
        with ExitStack() as scope:
            def hook(obj,method,tag):
                scope.enter_context(patch.object(obj,method,wrap(getattr(obj,method),tag)))
            hook(sim,"step","physics_interface")
            hook(sim,"reset","reset")
            hook(train.Allocator,"choose","selection")
            hook(train.Allocator,"record","telemetry")
            hook(train.Allocator,"finish","ledger")
            hook(Trace,"capture_launch","feedback")
            hook(wp,"capture_launch","graph")
            hook(v3_many._Block,"__call__",lambda block,*args:"actor" if block.n==0 else "reward")
            hook(v2_graph.UpdateGraph,"__call__","minibatch")
            hook(t.optim.Adam,"step","adam")
            hook(t.nn.utils,"clip_grad_norm_","clip")
            t.cuda.synchronize()
            mark("other")
            res=coordinator(sim,lanes,updates,rollout)
            t.cuda.synchronize()
            mark("end")
        u=0;counts=Counter();span=Counter();cpu=Counter()
        for (tag,start,h),(_,end,h2) in zip(points,points[1:]):
            if tag=="boundary":
                u+=1
                check(counts["graph"]==(640 if sim.mode=="split" else 320) and
                      counts["selection"]==32 and counts["minibatch"]==256,"timing coverage")
                log.append(dict(update=u,stream_ms=dict(span),host_ms=dict(cpu),counts=dict(counts)))
                counts.clear();span.clear();cpu.clear()
                tag="other"
            if u==updates:break
            counts[tag]+=1
            span[tag]+=start.elapsed_time(end)
            cpu[tag]+=(h2-h)/1.e6
        check(u==updates,"update count")
        return res
    return timed


def run(path,arm):
    check(arm in ("N_q50","L_q50","N_event","N_adapt"),"unregistered")
    root=path.parent/"balance20"
    tmp=path/"run"/arm
    tmp.mkdir()
    (tmp/"checks").mkdir()
    (tmp/"models").symlink_to(root/"models",target_is_directory=True)
    history=[]
    make=v3_many._coordinator
    with patch.object(v3_many,"_coordinator",lambda:instrument(make(),history)):
        train.run(tmp,arm,probe=True)
    ref=load(root/"checks"/arm/"complete.json")
    got=load(tmp/"checks"/arm/"complete.json")
    match={k:got[k]==ref[k] for k in ("actors","masks","physics_hooks")}
    check(all(match.values()),"different policy or physics")
    middle=history[1:3]
    avg={k:sum(d["stream_ms"].get(k,0.) for d in middle)/2 for k in set().union(*(v["stream_ms"] for v in middle))}
    share={k:v/sum(avg.values()) for k,v in avg.items()}
    print(arm,match,share,flush=True)
    return dict(arm=arm,width=4096,updates=history,steady_mean_ms=avg,fraction=share,match=match,
          reference=digest(root/"checks"/arm/"complete.json"),source=digest(__file__),
          graph_clocks=got["clocks"],actor_hash=got["actors"],internal_s=got["internal_s"],
          units="CUDA stream intervals incl host gaps, markers, shared GPU scheduling. Host intervals overlap device work.")


if __name__=="__main__":
    path=Path(sys.argv[1]).resolve()
    arm=sys.argv[2]
    save(path/"results"/f"update-{arm}.json",run(path,arm))
