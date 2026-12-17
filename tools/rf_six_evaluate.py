"""Evaluate eight independent checkpoints on all three fixed E12 panels.

The simulator path and 384-wide policy calls are those of rf_long_eval.
Compact scoring retains E12 gates and is checked against the full scorer.
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"tools"),str(ROOT),str(ROOT/"scripts")]
from tools import rf_long_eval as ev
from tools.rf_six_campaign import check, load
from robofidelity.six import ARMS,SEEDS,digest,quota

PANELS={"now":"af203ed1ed877a450510f9926897603ae85f1204a80b83e0033002e5384e1d8c",
        "lag30":"61d8220be7795f0be2332cfd05c01f2b9e2e2588b5a707401ae4c5206312ef70",
        "straight":"20646db1f5c6269ce1ff2f764c038b471f80f05320bc6a671e37ba0a41de41c2"}
STEPS=tuple(range(64,513,64))
FIELDS=("full","before","dense_settled","speed","progress","position_ok","post_switch_count","exchange_joint")


def extractors():
    src=inspect.getsource(ev.extract)
    needle='verify_matrix(x,"straight") == MATRIX'
    check(src.count(needle)==1,"extract drift")
    versions={}
    for key,pin in PANELS.items():
        scope=dict(vars(ev))
        exec(compile(src.replace(needle,f"verify_matrix(x,{key!r}) == {pin!r}"),"<panel-check>","exec"),scope)
        versions[key]=scope["extract"]
    return versions


def inputs(base,arm,step):
    import torch
    result=[]
    manifest=load(base/"preflight.json")["initial"]
    for seed in SEEDS:
        path=base/arm/str(seed)
        start=load(path/"start.json")
        line=load_record(path/"progress.jsonl",step)
        file=path/f"update-{step:06d}.pt"
        h=digest(file)
        check(h==line["checkpoint"]["sha256"] and line["update"]==step and
              line["physics_steps"]==512*50*(32+quota(arm))*step,"bad checkpoint binding")
        cp=torch.load(file,map_location="cpu",weights_only=True)
        check(cp["seed"]==seed and cp["update"]==step and cp["treatment"]=="coupled"
              and cp["arm"]=="keep_avg" and cp["protocol"]==start["protocol"]
              and cp["protocol"]["method"]==arm and cp["protocol"]["updates"]==512,"policy identity")
        check(all(start[k]==v for k,v in manifest[str(seed)].items()) and
              cp["initial_sha256"]==start["initial_sha256"] and cp["schedule_sha256"]==start["schedule_sha256"],
              "initial or schedule mismatch")
        states=cp["optimizer"]["state"]
        check(len(states)==17 and all(int(row["step"])==step*32 for row in states.values()),"adam clock")
        a=hashlib.sha256()
        for name,x in sorted(cp["actor"].items()):
            check(bool(torch.isfinite(x).all()),"non-finite network")
            a.update(name.encode())
            a.update(x.contiguous().numpy().tobytes())
        actor=a.hexdigest()
        if step==512:
            check(load(base/arm/"complete.json")["actors"][str(seed)]==actor,"wrong final network")
        result.append((dict(seed=seed,method=arm,update=step,actor=actor,checkpoint=h),cp["actor"]))
    return result


def load_record(file,step):
    lines=file.read_bytes().splitlines()
    check(len(lines)>=step,"missing log")
    return json.loads(lines[step-1])


def compact(x,native):
    """E11 velocity/latch and E12 exchange code, E11 exact projected positions."""
    import numpy as np
    from p03.e11_signal import panel_metrics
    from p04.e12_score import exchanges
    ids=np.arange(64,384)
    check(np.array_equal(np.flatnonzero(x["stop"]>=0),ids),"panel IDs")
    check(np.array_equal(x["reason"]==0,x["first"]==600),"termination mismatch")
    full=x["first"][ids]==600
    perf,signals=panel_metrics(x,ids,full,native["qvel"])
    valid=full.copy()
    for name in ("qpos","qvel","ctrl","torque","fz","warning"):
        v=native[name]
        valid &= np.isfinite(v).reshape(6000,384,-1).all(axis=(0,2))[ids]
    start=x["stop"][ids]
    release=x["restart"][ids]
    heading=np.cumsum(x["omega"][:,ids]*.02,axis=0)
    request=x["request"][:,ids]
    position=np.zeros(320,dtype=bool)
    switches=np.full(320,-1,dtype=int)
    good=np.flatnonzero(valid)
    for lo in range(0,len(good),8):
        batch=good[lo:lo+8]
        hd=np.repeat(heading[:,batch],10,axis=0)
        direction=np.stack((np.cos(hd),np.sin(hd)),axis=2)
        q=native["qpos"][:,ids[batch],:2].astype(float)
        dx=np.diff(q,axis=0,prepend=x["q0"][ids[batch],:2][None].astype(float))
        along=np.sum(dx*direction,axis=2)
        for j,i in enumerate(batch):
            position[i]=all(along[t*10:t*10+500,j].sum()>=.5*(request[t:t+50,i].sum()*.02)
                            for t in (start[i]-50,release[i]))
    for i in np.flatnonzero(x["first"][ids]>=release+50):
        t=release[i]*10
        switches[i]=exchanges(native["fz"][t:t+500,ids[i]].astype(float))[0]
    signals.update(full=full,position_ok=position,post_switch_count=switches,
                   exchange_joint=signals["dense_joint"] & position & (switches>0))
    def packed(bits):
        return np.packbits(bits,bitorder="little").tobytes().hex()
    counts={k:int(signals[k].sum()) for k in FIELDS if k!="post_switch_count"}
    counts["switch"]=int((switches>0).sum())
    stats=dict(counts=counts,all384=perf["all"],strict=counts["exchange_joint"],
               mask={k:packed(signals[k]) for k in FIELDS if k!="post_switch_count"},
               exchange=switches.tolist(),first=x["first"].tolist(),reason=x["reason"].tolist(),
               groups=[int(x.sum()) for x in np.split(signals["exchange_joint"],5)])
    return stats,signals


def full_check(x,native,signals,perf,tmp):
    """Check every decision and reason against the historical locked scorer."""
    import numpy as np
    from p07.panel import locked_score
    with tempfile.TemporaryDirectory(dir=tmp,prefix="rf-validate-") as d:
        dest=Path(d)
        src=dest/"src"
        src.mkdir()
        np.savez(src/"commands.npz",**x,hz=50)
        np.savez(src/"native500.npz",**native)
        ref=locked_score(src,dest/"out")
        check(ref["all384"]==perf["all384"],"E12 full failures disagree")
        with np.load(dest/"out"/"cases.npz") as z:
            for k in FIELDS:
                check(np.array_equal(z[k],signals[k]),"E12 decision mismatch: "+k)


def evaluate(base,arm,step,dest,tmp,check_one=()):
    import numpy as np
    import torch,warp,mujoco,mujoco_warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    check((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0"),"stack")
    torch.set_num_threads(1)
    warp.config.quiet=True
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    start=time.perf_counter()
    inputs_dir=ROOT/"assets/go2"
    cfg,source=ev.inputs(inputs_dir)
    models=inputs(base,arm,step)
    extract=extractors()
    trials=[(dict(meta,panel=panel),actor) for panel in PANELS for meta,actor in models]
    labels=[m["panel"] for m,_ in trials]
    check(digest(ROOT/"data/restart_cross/evaluation-repair.json")==
          "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","invalid E12 config")
    checks=[]
    rows=[]
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"),ev.physics(gpu,inputs_dir,"fixed") as calls:
        matrices={k:schedule(k) for k in PANELS}
        def tiled(matrix,n):
            check(n==len(labels),"wrong batch size")
            return {k:np.concatenate([matrices[panel][k] for panel in labels],axis=-1) for k in matrix}
        with patch.object(ev,"tiled",tiled):
            recorded=ev.rollout(cfg,trials,matrices["straight"])
        with ev.model_paths(gpu,inputs_dir):
            for lane,(meta,_) in enumerate(trials):
                panel=meta["panel"]
                x,native,diag=extract[panel](recorded,lane,matrices[panel],cfg)
                perf,signals=compact(x,native)
                hashes={k:hashlib.sha256(native[k]).hexdigest() for k in
                        ("qpos","qvel","ctrl","fz","torque","normalized_actor","warning")}
                if lane in check_one:
                    full_check(x,native,signals,perf,tmp)
                    checks.append(lane)
                rows.append(dict(**meta,**diag,**perf,hashes=hashes))
                print(arm,step,panel,meta["seed"],perf["strict"],perf["all384"]["fall"],flush=True)
                del x,native,signals
    report=dict(schema="rf.six.eval.v1",method=arm,update=step,solver="fixed",training_updates=0,
                script=digest(__file__),runner=digest(ev.__file__),configuration=source,
                matrix=PANELS,worlds=384*len(trials),physics_steps=384*len(trials)*60000,
                gpu=torch.cuda.get_device_name(0),warp=warp.__version__,torch=str(torch.__version__),
                mjwarp=mujoco_warp.__version__,mujoco=mujoco.__version__,numpy=np.__version__,
                calls=calls,loop_s=recorded[-1],elapsed_s=time.perf_counter()-start,
                locked_crosscheck=checks,rows=rows)
    ev.save(dest.parent,dest.name,report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--step",type=int,choices=STEPS,required=True)
    p.add_argument("--verify",action="store_true")
    p.add_argument("--tmp",type=Path)
    a=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent only")
    check(not a.out.exists(),"new result file required")
    a.out.parent.mkdir(parents=True,exist_ok=True)
    evaluate(a.base,a.arm,a.step,a.out,a.tmp,(0,9,18) if a.verify else ())
