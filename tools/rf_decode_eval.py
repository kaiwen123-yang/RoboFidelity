"""Frozen 8015 E12 scoring with paired pre-tanh policy noise.

CODEX_HOOK=0 python -B -u tools/rf_decode_eval.py --weights DIR --out NEW --tmp /dev/shm --reference RUNS
For a CPU-only fingerprint and first-failure check use --compare --out NEW --reference RUNS.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_long_eval as ev
from robofidelity.rf_train import require, sha

SEEDS = (23017,23018,23019)
FRONT = (2,5)
REFS = {23017:"fall15a.json",23018:"fall23018.json",23019:"fall23019.json"}
CHECKPOINTS = {
    "stock":"b0cdebc41c3a2b25529fc3e8cedda982b059c53402159c05201bbdba618a175b",
    "fixed":"994e13390f540166137e3eeb0de8b95a9c89c5916a4b58940d706d46ca3690ae",
}


def design():
    for seed in (None,*SEEDS):
        for key in ("stock","fixed"):
            yield key,seed,"all" if seed else "det"
    yield "fixed",SEEDS[0],"front"
    yield "fixed",SEEDS[0],"other"


def name_of(train,seed,mask):
    return f"{train}-{mask}"+(f"-{seed}" if seed else "")


def perturbation(draw,std,mask):
    """Same underlying draw in both policies and all subsets."""
    delta = std*draw
    if mask == "front":
        delta[:,:,[i for i in range(12) if i not in FRONT]] = 0
    elif mask == "other":
        delta[:,:,list(FRONT)] = 0
    else:
        require(mask=="all","unknown joint subset")
    return delta


@contextmanager
def decoding(trials,deltas):
    """Use the observation clock, never the count of actor invocations.

    The second call computes the unused mirror diagnostic. Reflect the
    current perturbation there without drawing or advancing the clock.
    The original loop applies tanh once and feeds back that same action.
    """
    import torch
    from p03.cmd_common import mirror_indices
    original = ev.runner
    ix,sign = mirror_indices("cuda")
    clock = dict(observations=0,actions=0,mirrors=0)
    calls = 0

    def wrap(legacy,matrix,observe):
        def tick(*args):
            nonlocal calls
            require(calls == (2 if clock["observations"] else 0),"actor/mirror clock")
            calls = 0
            clock["observations"] += 1
            return observe(*args)
        panel = original(legacy,matrix,tick)
        def execute(sim,predict,*args):
            def decode(x):
                nonlocal calls
                t = clock["observations"]-1
                require(0 <= t < ev.T and calls in (0,1),"unexpected actor invocation")
                mirror = calls == 1
                calls += 1
                clock["mirrors" if mirror else "actions"] += 1
                mu = predict(x)
                result = []
                for (meta,_),value in zip(trials,mu.split(ev.N),strict=True):
                    if meta["case"] in deltas:
                        delta = deltas[meta["case"]][t]
                        if mirror:
                            delta = delta[:,ix[:12]]*sign[:12]
                        value = value + delta
                    result.append(value)
                return torch.cat(result)
            return panel(sim,decode,*args)
        return execute
    with patch.object(ev,"runner",wrap):
        yield clock
    require(calls==2 and set(clock.values())=={ev.T},"incomplete decode clock")


def validate_reference(folder,report):
    """A compact per-lane comparison against the three archived fall tests."""
    result = {}
    for seed,file in REFS.items():
        path = folder/file
        ref = json.loads(path.read_bytes())
        require(ref["seed"]==seed and ref["solver"]=="fixed" and ref["worlds_per_arm"]==ev.N
                and ref["steps"]==ev.T and ref["training_updates"]==0
                and ref["matrix"]==report["command_digest"] and ref["weights"]==report["weights"],
                "incompatible fall diagnostic "+file)
        compare = {"stock-det":"stock","fixed-det":"fixed",f"fixed-all-{seed}":"noise100"}
        if seed != 23017:
            compare[f"stock-all-{seed}"] = "stock_noise100"
        conditions = {}
        for case,key in compare.items():
            a,b = report["arms"][case], ref["arms"][key]
            require(b["input_hash"]==ref["matrix"],"nonstandard comparison matrix")
            differences = {}
            for field in ("first","reason"):
                indices = [i for i,(u,v) in enumerate(zip(a[field],b[field],strict=True)) if u!=v]
                differences[field] = indices
            conditions[case] = dict(key=key,differences=differences,falls=b["falls"])
        result[file] = dict(sha256=sha(path),conditions=conditions)
    covered = set().union(*(set(x["conditions"]) for x in result.values()))
    return dict(references=result,not_compared=sorted(set(report["arms"])-covered),
                matches=not any(ids for x in result.values() for r in x["conditions"].values()
                                for ids in r["differences"].values()))


def audit(folder,reference):
    summary = json.loads((folder/"summary.json").read_bytes())
    require(summary["schema"]=="rf-decode-1" and summary["matrix"]==ev.MATRIX and
            summary["script"]==sha(__file__) and summary["runner"]==sha(ev.__file__),"protocol mismatch")
    require(set(summary["arms"])=={name_of(*x) for x in design()},"missing condition")
    for key,row in summary["arms"].items():
        file = folder/(key+".json")
        require(sha(file)==row["sha256"],"lane file mismatch")
        detail = json.loads(file.read_bytes())
        require(all(detail[k]==v for k,v in row.items() if k!="sha256"),"lane summary mismatch")
        require(row["first"][64:]==detail["cases"]["first"] and
                row["reason"][64:]==detail["cases"]["reason"] and
                row["strict"]==sum(detail["cases"]["exchange_joint"]) and
                row["all384"]["fall"]==sum(bool(i&1) for i in row["reason"]),"case accounting")
    if reference is not None:
        check = validate_reference(reference,summary)
        if "diagnostics" in summary:
            require(summary["diagnostics"]==check,"changed diagnostic comparison")
        require(check["matches"],"first-failure disagreement, retained in output")
        print("verified",len(check["references"]),"references; missing prior controls",check["not_compared"])


def run(args):
    import torch
    import numpy as np
    import mujoco,mujoco_warp,warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    from p08.v3_solver_test import digest
    require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"standalone only")
    require((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==
            ("4.0.0","4.0.0","1.20.0"),"require pinned solver")
    torch.set_num_threads(1)
    warp.config.quiet = True
    if os.getenv("WARP_CACHE_PATH"):
        warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    base = ROOT/"assets/go2"
    cfg,source = ev.inputs(base)
    for key,h in CHECKPOINTS.items():
        require(sha(args.weights/(key+"-8015.pt"))==h,"unverified checkpoint "+key)
    weights = ev.models(args.weights,[8015])
    models = {m["train"]:(m,state) for m,state in weights}
    stds = {}
    for key in models:
        logstd = torch.load(args.weights/(key+"-8015.pt"),map_location="cpu",weights_only=True)["logstd"]
        require(logstd.shape==(12,) and torch.isfinite(logstd).all(),"invalid distribution")
        stds[key] = logstd.cuda().exp()
    trials,deltas,draws,draw_hashes = [],{},{},{}
    for seed in SEEDS:
        eps = torch.randn((ev.T,ev.N,12),generator=torch.Generator().manual_seed(seed))
        draw_hashes[str(seed)] = hashlib.sha256(eps.numpy()).hexdigest()
        draws[seed] = eps.cuda()
    for train,seed,mask in design():
        meta,state = models[train]
        case = name_of(train,seed,mask)
        trials.append((dict(meta,case=case,noise_seed=seed,mask=mask),state))
        if seed is not None:
            deltas[case] = perturbation(draws[seed],stds[train],mask)
    require(torch.equal(deltas["fixed-front-23017"]+deltas["fixed-other-23017"],
                        deltas["fixed-all-23017"]),"noncomplementary perturbations")
    args.out.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"),ev.physics(gpu,base,"fixed") as counts:
        matrix = schedule("straight")
        summary = dict(schema="rf-decode-1",script=sha(__file__),runner=sha(ev.__file__),source=source,
                       command_digest=digest(matrix),matrix=ev.MATRIX,weights=[m for m,_ in weights],
                       worlds=ev.N*len(trials),training_updates=0,steps=ev.T,device=torch.cuda.get_device_name(0),
                       solver="fixed",panel="straight",arm="coupled",training_seed=8015,torch=str(torch.__version__),
                       numpy=np.__version__,mujoco=mujoco.__version__,mjwarp=mujoco_warp.__version__,warp=warp.__version__,
                       sigma={k:s.cpu().tolist() for k,s in stds.items()},front=list(FRONT),
                       cpu_gaussian_sha256=draw_hashes,arms={})
        print("starting",summary["worlds"],"worlds",flush=True)
        with decoding(trials,deltas) as clock:
            recorded = ev.rollout(cfg,trials,matrix)
        summary.update(clock=clock,loop_s=recorded[-1])
        with ev.model_paths(gpu,base):
            for i,(meta,_) in enumerate(trials):
                sl = slice(i*ev.N,(i+1)*ev.N)
                failure = {k:recorded[0][k][sl].cpu().tolist() for k in ("first","reason")}
                detail = ev.score(recorded,i,matrix,cfg,dict(meta,**failure),args.tmp)
                key = meta["case"]
                file = key+".json"
                ev.save(args.out,file,detail)
                summary["arms"][key] = dict(meta,**failure,strict=detail["strict"],all384=detail["all384"],
                                            stops=detail["stops"],sha256=sha(args.out/file))
                print(key,detail["strict"],detail["all384"],flush=True)
    summary.update(construction_calls=counts,elapsed_s=time.perf_counter()-start)
    ev.save(args.out,"summary.json",summary)
    if args.reference is not None:
        summary["diagnostics"] = validate_reference(args.reference,summary)
        ev.save(args.out,"summary.json",summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reference",type=Path,help="folder with fall15a.json, fall23018.json, fall23019.json")
    p.add_argument("--tmp",type=Path)
    p.add_argument("--compare",action="store_true",help="read existing results only")
    args = p.parse_args()
    if not args.compare:
        if args.weights is None:
            p.error("--weights required for evaluation")
        run(args)
    audit(args.out,args.reference)


if __name__=="__main__":
    main()
