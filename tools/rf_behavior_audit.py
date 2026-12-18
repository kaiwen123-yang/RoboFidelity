"""Preflight comparisons and full provenance / quota / optimizer audit. CPU only."""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import statistics as ss
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,save,load,digest
from tools.rf_six_export import FIELDS,COUNTS,read_rows,filehash
from tools.rf_six_campaign import INITIAL
from robofidelity.behavior import ARMS,ENDPOINTS,mode,substeps
LANDMARKS=(128,256,384,448)

SHORT=tuple(range(92101,92109))
KEYS=("actor","critic","logstd","aux","optimizer","rng","cuda_rng","episode_serial","previous_gyro")
LOGKEYS=(*FIELDS,"actor_loss","critic_loss","auxiliary_loss","counts","totals","physics_steps","optimizer_steps",
         "policy_decisions","feedback_steps","curvature_rad2","bonus")
POINTS=tuple(range(64,513,64))


def ident(d):
    return {k:load(d/"start.json")[k] for k in INITIAL}


def checkpoint(path,step):
    import torch
    return torch.load(path/f"update-{step:06d}.pt",map_location="cpu",weights_only=True)


def equal(a,b):
    import torch
    if isinstance(a,torch.Tensor):return a.dtype==b.dtype and torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(u,v) for u,v in zip(a,b))
    return a==b


def compare(base,test,step,allseeds):
    for seed in map(str,allseeds):
        left,right=base/seed,test/seed
        check(ident(left)==ident(right),"initial: "+str(seed))
        a,b=[read_rows(d/"progress.jsonl",step) for d in (left,right)]
        for j,(x,y) in enumerate(zip(a,b,strict=True)):
            for k in LOGKEYS:check(x[k]==y[k],f"drift {test.name} {seed} {j+1} {k}")
        if (left/f"update-{step:06d}.pt").exists() and (right/f"update-{step:06d}.pt").exists():
            x,y=checkpoint(left,step),checkpoint(right,step)
            for k in KEYS:check(equal(x[k],y[k]),f"checkpoint drift {seed} {k}")
    return dict(base=base.name,test=test.name,updates=step,lanes=len(allseeds),log_fields=LOGKEYS,
                weights=(base/str(allseeds[0])/f"update-{step:06d}.pt").exists())


def verify_mask(path,meta):
    import numpy as np
    steps=meta["updates"]
    seeds=meta["seeds"]
    width=len(seeds)
    masks=np.fromfile(path/"masks.bin",dtype="u1").reshape(steps,32,width,64)
    q=512 if meta["method"] in ("high","same_strict") else 0 if meta["method"] in ("loose","coarse") else 128
    rows=read_rows(path/"blocks.jsonl",steps)
    for i,row in enumerate(rows,1):
        m=masks[i-1]
        check(row["mask"]==hashlib.sha256(m.tobytes()).hexdigest() and row["update"]==i,"mask")
        check(row["quota"]==q and np.all(np.unpackbits(m,axis=-1).sum(-1)==q),"individual quota")
        check(np.isfinite(row["stats"]).all() and len(row["stats"])==width and
              all(len(s)==len(meta["fields"]) and s[-1]>0 for s in row["stats"]),"invalid predictor")
    return rows


def preflight(root):
    import torch
    torch.set_num_threads(1)
    base=root/"checks"
    comparisons=[compare(base/"ref8",base/"ref1",12,SHORT[:1]),compare(base/"ref8",base/"high",12,SHORT),
           compare(base/"ref8",base/"same_high",4,SHORT),compare(base/"ref8",base/"same_strict",4,SHORT),
           compare(base/"ref_low",base/"same_low",2,SHORT)]
    for axis in ("N","L"):
        comparisons.append(compare(base/(axis+"_outcome"),base/(axis+"_solo"),12,SHORT[:1]))
    comparisons.append(compare(base/"ref_low",base/"coarse",2,SHORT))
    ids={str(s):ident(base/"ref8"/str(s)) for s in SHORT}
    stats={}
    for arm in ARMS:
        path=base/arm
        meta=load(path/"run.json")
        x=load(path/"complete.json")
        check(meta["seeds"]==list(SHORT) and meta["updates"] in (2,12),"wrong pilot")
        check(meta["source"]["source"]==digest(ROOT/"tools/rf_behavior_train.py") and
              meta["source"]["rule"]==digest(ROOT/"robofidelity/behavior.py") and
              meta["source"]["backend"]["gpu"]==digest(ROOT/"tools/rf_behavior_gpu.py") and
              meta["source"]["risk"]==digest(root/"models/local.json"),"pilot source drift")
        check(all(ident(path/k)==v for k,v in ids.items()),"unpaired pilot")
        rows=verify_mask(path,meta)
        check(x["run"]==digest(path/"run.json") and x["masks"]==digest(path/"masks.bin") and
              x["blocks"]==digest(path/"blocks.jsonl"),"pilot proof")
        stats[arm]=dict(seconds=x["internal_s"],updates=meta["updates"],masks=x["masks"],record=digest(path/"complete.json"),
                         loop_s=x["loop_s"],seconds_per_update=ss.median([y["from_loop_s"]-w["from_loop_s"]
                                      for w,y in zip(rows,rows[1:])]),peak_mib=x["peak_mib"],
                         partial=sum(v["partial"] for row in rows for v in row["counts"].values()))
        if arm in ("N_outcome","L_outcome","high"):
            check(stats[arm]["partial"]>0,"reset test")
    for a in ("N","L"):
        check(len({(base/(a+"_"+rule)/"masks.bin").read_bytes()[:32768] for rule in
                   ("random","event","td","outcome","guard")})==5,"identical allocation")
    for k in ("split","tolerance"):
        r=load(base/(k+".json"))
        check(r["worlds"]==4096 and all(x["mismatch"]==0 for x in r["data"].values()) and
              r["data"]["qpos"]["contrast"] and r["source"]==digest(ROOT/"tools/rf_behavior_gpu.py"),"physical isolation")
    return dict(schema="rf.behavior.preflight.v1",pilot=stats,comparisons=comparisons,initial=ids,
          model=digest(root/"models/local.json"),forecast=digest(root/"models/forecast.json"),
          checks={k:digest(base/(k+".json")) for k in ("split","tolerance","local-val")})


def audit(root,folder,cohort,arm,seeds):
    import torch
    torch.set_num_threads(1)
    meta=load(folder/"run.json")
    end=load(folder/"complete.json")
    plan=load(root/"design.json")
    check(meta["seeds"]==seeds and meta["worlds"]==4096 and meta["updates"]==512 and meta["method"]==arm
          and meta["cohort"]==cohort and meta["mode"]==mode(arm),"training identity")
    check(meta["source"]["source"]==plan["programs"]["tools/rf_behavior_train.py"] and
          meta["source"]["risk"]==plan["local"] and
          meta["source"]["rule"]==plan["programs"]["robofidelity/behavior.py"],"source")
    check(end["blocks"]==digest(folder/"blocks.jsonl") and end["run"]==digest(folder/"run.json") and
          end["masks"]==digest(folder/"masks.bin") and all(end["physics_hooks"].values()),"clock evidence")
    check([v[0] for v in end["clocks"]]==[1,32,160,320,352,4096,8192,12288,16384] and
          max(x[1] for x in end["clocks"])<.00006,"physics drift")
    rows=verify_mask(folder,meta)
    forecasts={}
    for u in LANDMARKS:
        path=folder/f"forecast-{u}.json"
        r=load(path)
        check(r["run"]==end["run"] and u==r["step"]<=r["at_update"]<512 and r["model"]==plan["forecast"],
              "prospective forecast")
        forecasts[str(u)]=r
    learners={}
    for s in map(str,seeds):
        d=folder/s
        start=load(d/"start.json")
        check(start["seed"]==int(s) and start["protocol"]["method"]==arm and start["protocol"]["training_worlds"]==512,
              "start")
        logs=read_rows(d/"progress.jsonl",512)
        check(end["logs"][s]==digest(d/"progress.jsonl") and len((d/"progress.jsonl").read_bytes().splitlines())==512,
              "training log")
        totals=Counter();points={}
        for u,(a,b) in enumerate(zip(logs,rows,strict=True),1):
            check((a["update"],a["optimizer_steps"],a["feedback_steps"],a["policy_decisions"],a["physics_steps"])
                  ==(u,32*u,163840*u,16384*u,substeps(arm,u)) and b["physical_steps"]==substeps(arm,u),
                  "counter")
            totals.update(a["counts"])
            check(a["counts"]==b["counts"][s] and dict(totals)==a["totals"] and all(math.isfinite(a[k]) for k in FIELDS),
                  "learning")
            if u not in (1,*POINTS):continue
            h=digest(d/f"update-{u:06d}.pt")
            check(h==a["checkpoint"]["sha256"]==b["checkpoint"][s],"digest")
            if u in LANDMARKS:check(forecasts[str(u)]["rows"][s]["checkpoint"]==h,"forecast checkpoint")
            cp=checkpoint(d,u)
            check(cp["seed"]==int(s) and cp["update"]==u and cp["protocol"]==start["protocol"]
                  and cp["initial_sha256"]==start["initial_sha256"] and cp["schedule_sha256"]==start["schedule_sha256"],
                  "optimizer identity")
            opt=cp["optimizer"]["state"]
            check(len(opt)==17 and all(int(q["step"])==32*u for q in opt.values()),"optimizer history")
            actor=hashlib.sha256()
            for name,w in sorted(cp["actor"].items()):
                check(bool(torch.isfinite(w).all()),"nonfinite actor")
                actor.update(name.encode());actor.update(w.contiguous().numpy().tobytes())
            points[str(u)]=dict(actor=actor.hexdigest(),checkpoint=h)
        final=load(d/"result.json")
        check(final["status"]=="trained" and final["actor_hash"]==points["512"]["actor"]==end["actors"][s],"final")
        learners[s]=dict(init=ident(d),counts=dict(totals),checkpoints=points)
    return dict(schema="rf.behavior.record.v1",method=arm,seeds=seeds,cohort=cohort,source=meta["source"],
        design=digest(root/"design.json"),device=meta["device"],total_decisions=67108864,physics=substeps(arm),
        evidence=digest(folder/"complete.json"),run=end["run"],masks=end["masks"],blocks=end["blocks"],logs=end["logs"],
        learners=learners,forecasts=forecasts,loop_s=end["loop_s"],internal_s=end["internal_s"],
        timing={str(u):rows[u-1]["from_process_s"] for u in POINTS},audit=digest(__file__))


def archive(folder,out):
    files=["run.json","complete.json","blocks.jsonl","masks.bin",*(f"forecast-{u}.json" for u in LANDMARKS)]
    for s in load(folder/"run.json")["seeds"]:
        files.extend(f"{s}/{f}" for f in ("start.json","result.json","progress.jsonl"))
        files.extend(f"{s}/update-{u:06d}.pt" for u in (1,*POINTS))
    check(len(files)==104 and all((folder/f).is_file() and not (folder/f).is_symlink() for f in files),"manifest")
    tmp=out.with_suffix(".partial")
    with tmp.open("xb") as target:
        subprocess.run(["tar","--zstd","--owner=0","--group=0","--numeric-owner","-cf","-",*files],
                       cwd=folder,stdout=target,check=True)
    check(subprocess.check_output(["tar","--zstd","-tf",str(tmp)],text=True).splitlines()==files,"tar")
    check(not out.exists(),"archive exists")
    tmp.replace(out)
    return dict(name=out.name,bytes=out.stat().st_size,sha256=filehash(out),files=len(files))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--wave")
    a=p.parse_args()
    root=a.root.resolve()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","isolated CPU audit")
    if not a.wave:save(root/"preflight.json",preflight(root))
    else:
        w=load(root/"design.json")["waves"][a.wave]
        r=audit(root,root/"run"/a.wave,w["cohort"],w["arm"],w["seeds"])
        clock=load(root/"log"/(a.wave+".time"))
        check(clock["rc"]==0 and clock["wall_s"]>=r["internal_s"],"process clock")
        r.update(clock=clock,archive=archive(root/"run"/a.wave,root/"bundles"/(a.wave+".tar.zst")))
        save(root/"records"/(a.wave+".json"),r)
