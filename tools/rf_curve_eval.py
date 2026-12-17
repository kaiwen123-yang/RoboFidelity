"""Frozen 8015 checkpoint curves on the straight panel. No training or 500 Hz trace."""
from __future__ import annotations

import argparse
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts")]
from tools import rf_long_eval as long
from tools import rf_curve_inputs as curve
from robofidelity.rf_train import inputs, physics, require, sha

N,T = long.N,long.T
LAGS = (25,5,1,0)


def actors(folder):
    import torch
    evidence = json.loads(curve.TABLE.read_bytes())
    curve.validate(evidence)
    result = []
    for meta in evidence["models"]:
        actor,state = curve.inspect_actor(folder,meta,torch)
        require(actor==meta["actor"],meta["name"])
        result.append((meta,state["actor"]))
    return result


def rollout(cfg,trials,matrix):
    import torch
    from p03 import cmd_common,cmd_eval
    from p04.e12_train import channels
    n = len(trials)*N
    sim = cmd_common.Plant(n,cfg)
    networks = []
    for _,state in trials:
        actor = cmd_common.net(12)
        actor.load_state_dict(state,strict=True)
        networks.append(actor.eval())

    def predict(x):
        return torch.cat([net(part) for net,part in zip(networks,x.split(N),strict=True)])

    previous = sim.v[:,3:6].clone()
    reset0,step0 = sim.reset,sim.step
    ticks = 0
    actions = torch.empty((T,n,12),device="cuda")
    def reset(mask):
        reset0(mask)
        previous[mask] = sim.v[mask,3:6]

    def observe(qj,vj,current,err,last,cmd,phase,unused):
        nonlocal ticks
        gyro,feedback = channels("keep_avg",current,previous,last)
        x = cmd_common.observation(qj,vj,gyro,err,feedback,cmd,phase,"track")
        previous.copy_(current)
        ticks += 1
        return x

    def step(action,bias,down):
        actions[ticks-1].copy_(action)
        return step0(action,bias,down)

    sim.reset,sim.step = reset,step
    run = long.runner(cmd_eval,long.tiled(matrix,len(trials)),observe)
    trace,elapsed = run(sim,predict,"track","commands",None)
    require(ticks==T,"incomplete schedule")
    trace["action"] = actions
    limits = [v.cpu().numpy() for v in (sim.neutral,sim.lo,sim.hi,sim.jlo,sim.jhi)]
    return trace,limits,elapsed


def describe(meta,trace,limits,matrix,cfg,lane):
    import numpy as np
    from p04.e12_eval import verify_matrix
    sl = slice(lane*N,(lane+1)*N)
    arr = {k:(v[sl] if k in ("q0","v0","first","reason") else v[:,sl]).contiguous().cpu().numpy()
           for k,v in trace.items() if k!="mirror_mse"}
    require(verify_matrix(dict(matrix,**arr),"straight")==long.MATRIX,"schedule mismatch")
    q,v,ctrl,action,first,reason = (arr[k] for k in ("pose","vel","ctrl","action","first","reason"))
    stop,restart = matrix["stop"],matrix["restart"]
    neutral,lo,hi,jlo,jhi = limits
    desired = neutral+np.asarray(cfg["action_scale"],np.float32)*action
    desired[:,:,::3] += matrix["bias"].astype(np.float32)[:,:,None]
    live = np.arange(T)[:,None]<=first[None,:]
    ctrl_error = np.abs(np.clip(desired,lo,hi)-ctrl)
    error = float(np.max(ctrl_error[live & np.isfinite(ctrl_error).all(axis=2)]))
    require(error < 3e-5, "control drift")
    height = q[:,:,2]
    up = 1.-2*(q[:,:,4]**2+q[:,:,5]**2)
    tilt = np.degrees(np.arccos(np.clip(up,-1.,1.)))
    omega = np.linalg.norm(v[:,:,3:6],axis=2)
    low = height < .12
    tipped = up < .36
    bad = ((q[:,:,7:]<jlo)|(q[:,:,7:]>jhi)).any(axis=2)
    invalid = ~np.isfinite(q).all(axis=2)|~np.isfinite(v).all(axis=2)
    why = (low|tipped).astype(np.int32)+2*bad+4*invalid
    detected = np.where(why.any(axis=0),np.argmax(why!=0,axis=0),T)
    indices = np.arange(N)
    last = np.minimum(first,T-1)
    require(np.array_equal(first,detected) and np.array_equal(reason,why[last,indices]),
            "first/reason disagrees with pose and velocity")
    code = (low[last,indices].astype(np.int32)+2*tipped[last,indices])*(first<T)
    warnings = int(np.count_nonzero(arr["warning"][live]))
    totals = dict(n=N,completed=int((first==T).sum()),failed=int((first<T).sum()),
                  fall=int(((reason&1)!=0).sum()),joint_limit=int(((reason&2)!=0).sum()),
                  nonfinite=int(((reason&4)!=0).sum()),warnings=warnings)
    fell = (reason&1)!=0
    masks = dict(no_stop=stop<0,before_stop=(stop>=0)&(first<stop),
                 stopped=(stop>=0)&(first>=stop)&(first<restart),after_restart=(restart>=0)&(first>=restart))
    stages = {k:int((fell&m).sum()) for k,m in masks.items()}
    require(sum(stages.values())==totals["fall"],"timing classification")
    causes = dict(height_only=int((code==1).sum()),tilt_only=int((code==2).sum()),both=int((code==3).sum()))
    require(sum(causes.values())==totals["fall"],"incomplete fall classification")

    def numbers(x):
        return [float(value) if np.isfinite(value) else None for value in x]
    def stats(x):
        x = x[np.isfinite(x)]
        return numbers(np.quantile(x,[0,.25,.5,.75,1])) if len(x) else []
    def window(lag):
        valid = fell & (first>=lag)
        at = first[valid]-lag
        return dict(n=int(valid.sum()),height_m=stats(height[at,indices[valid]]),
                    tilt_deg=stats(tilt[at,indices[valid]]),angular_speed=stats(omega[at,indices[valid]]))

    # Terminal row for failures, final row for completed cases. No reset tail.
    cases = dict(first=first.tolist(),reason=reason.tolist(),fall_cause=code.tolist(),
                 z_m=numbers(height[last,indices]),up=numbers(up[last,indices]),
                 tilt_deg=numbers(tilt[last,indices]),angular_speed=numbers(omega[last,indices]))
    for field,val,reduce in (("min_z_m",height,np.min),("max_tilt_deg",tilt,np.max)):
        cases[field] = numbers(reduce(np.where(live,val,np.inf if reduce is np.min else -np.inf),axis=0))
    matched = None
    if meta["update"]==512:
        saved = json.loads((ROOT/"data/rf_long_eval"/(meta["train"]+"-8015.json")).read_bytes())
        require(saved["actor"]==meta["actor"] and saved["checkpoint"]==meta["checkpoint"],"wrong anchor")
        require(saved["cases"]["world"]==list(range(64,N)),"wrong case order")
        matched = dict(all384=totals==saved["all384"],**{
            key:int(np.count_nonzero(np.asarray(cases[key][64:])!=saved["cases"][key]))
            for key in ("first","reason")})
    row = {k:meta[k] for k in ("name","train","seed","update","actor","initial","schedule","source","checkpoint")}
    return dict(row,lane=lane,all384=totals,causes=causes,stages=stages,anchor=matched,
                max_target_error_rad=error,first_fall_seconds=stats((first[fell]+1)*.02),
                fall_windows={str(lag):window(lag) for lag in LAGS},
                cases=cases,trace_sha256={k:sha256(a.tobytes()).hexdigest() for k,a in arr.items()})


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--batch",type=int,default=18,choices=range(1,19))
    cli.add_argument("--check-inputs",action="store_true")
    args = cli.parse_args()
    if args.check_inputs:
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    import torch
    torch.set_num_threads(1)
    trials = actors(args.weights)
    anchors = [ROOT/f"data/rf_long_eval/{label}-8015.json" for label in ("fixed","stock")]
    require(all(f.is_file() for f in anchors),"missing terminal anchors")
    if args.check_inputs:
        print("verified",len(trials),"actors")
        return
    require(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run only")
    base = Path(os.getenv("RF_FIXTURE_ROOT",ROOT/"assets/go2")).resolve()
    cfg,provenance = inputs(base)
    import numpy as np
    import warp,mujoco,mujoco_warp
    from p02x import gpu
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    require((mujoco.__version__,mujoco_warp.__version__,warp.__version__)==
            ("4.0.0","4.0.0","1.20.0"),"unexpected numerical stack")
    warp.config.quiet = True
    if os.getenv("WARP_CACHE_PATH"):
        warp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
    config = ROOT/"data/restart_cross"
    require(sha(config/"evaluation-repair.json")==
            "6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894","bad command identity")
    args.out.mkdir(parents=True,exist_ok=False)
    report = dict(schema="rf.curve15.eval.v1",script=sha(__file__),source=provenance,
                  inputs=sha(curve.TABLE),runner=sha(long.__file__),anchors={p.name:sha(p) for p in anchors},
                  solver="fixed",training_updates=0,panel="straight",matrix=long.MATRIX,
                  batch=args.batch,models=[],waves=[],torch=str(torch.__version__),numpy=np.__version__,
                  device=torch.cuda.get_device_name(0),mujoco=mujoco.__version__,mjwarp=mujoco_warp.__version__,
                  warp=warp.__version__,lags_actions=LAGS,quantiles=[0,.25,.5,.75,1])
    start = time.perf_counter()
    with patch.object(cmd_eval,"PLAN",config), physics(gpu,base,"fixed") as counts:
        matrix = schedule("straight")
        report["stop"],report["restart"] = matrix["stop"].tolist(),matrix["restart"].tolist()
        for i in range(0,len(trials),args.batch):
            group = trials[i:i+args.batch]
            names = [m["name"] for m,_ in group]
            print("running",names,flush=True)
            trace,limits,elapsed = rollout(cfg,group,matrix)
            report["waves"].append(dict(names=names,worlds=N*len(group),loop_s=elapsed))
            for lane,(meta,_) in enumerate(group):
                row = describe(meta,trace,limits,matrix,cfg,lane)
                name = meta["name"]+".json"
                long.save(args.out,name,row)
                report["models"].append(dict(name=meta["name"],all384=row["all384"],anchor=row["anchor"],
                                             sha256=sha(args.out/name)))
                print(name,row["all384"],row["anchor"],flush=True)
            del trace
            gc.collect()
            torch.cuda.empty_cache()
    report.update(construction_calls=counts,elapsed_s=time.perf_counter()-start)
    long.save(args.out,"summary.json",report)
    require(all(m["anchor"]==dict(all384=True,first=0,reason=0) for m in report["models"]
                if m["anchor"] is not None),"anchor drift, inspect retained records")


if __name__=="__main__":
    main()
