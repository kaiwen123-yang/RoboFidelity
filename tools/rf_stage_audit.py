"""Verify source identity, cumulative physics, shared prefixes, and each saved optimizer."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from robofidelity.stages import (MAIN, ORDER, PARENTS, PROFILE, REUSE, SEEDS, Scheduler,
                               expected_steps, scheduled)
from robofidelity.six import digest
from tools.rf_six_campaign import INITIAL, check, load, validate
from tools.rf_six_export import save, read_rows, FIELDS, COUNTS


def design(root):
    p=load(root/"design.json")
    check((p["main"],p["order"],p["seeds"])==(list(MAIN),list(ORDER),list(SEEDS)),"wrong matrix")
    check(p["initial"]==digest(root/"full/preflight.json"),"initializations")
    for name,h in p["programs"].items():
        check(digest(ROOT/name)==h,"program drift "+name)
    for arm,profile in PROFILE.items():
        check(p["counts"][arm]==dict(profile=list(profile),high_times=scheduled(arm),
                                    physics_per_seed=expected_steps(arm)),"wrong budget")
    return p


def old_record(root,arm):
    source=root.parent/"six"/"records"/f"{arm}-512.json"
    check(digest(source)==load(root/"design.json")["reuse"][arm]["record"],"old report")
    return load(source)


def baseline(root):
    p=design(root)
    base=root.parent/"six"
    ids=load(root/"full/preflight.json")["initial"]
    rows={}
    for arm in REUSE:
        original=old_record(root,arm)
        v=validate(base/"full"/arm,arm,512,ids.copy())
        check(all(original["verified"][k]==x for k,x in v.items()),"training changed")
        check(all(original["learners"][k]["init"]==i for k,i in ids.items()),"seed drift")
        for step,sha in p["reuse"][arm]["evals"].items():
            src=base/"scores"/f"{arm}-{step}.json"
            check(digest(src)==sha==load(src.with_suffix(".time"))["sha256"],"eval digest")
            scores=load(src)
            check(scores["method"]==arm and scores["update"]==int(step) and len(scores["rows"])==24,
                  "incomplete previous E12")
            for row in scores["rows"]:
                ck=original["learners"][str(row["seed"])]["checkpoints"][step]
                check(all(row[k]==h for k,h in ck.items()),"actor binding")
        rows[arm]=dict(training=v["records"],worlds=original["worlds"],
                       snapshots=72,evals=8,source=original["source"],seconds=original["elapsed_s"])
    return dict(schema="rf.stage.reuse.v1",matrix=digest(root/"design.json"),arms=rows)


def actor_sha(cp):
    import torch
    h=hashlib.sha256()
    for k,v in sorted(cp["actor"].items()):
        check(bool(torch.isfinite(v).all()),"nonfinite actor")
        h.update(k.encode())
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def check_blocks(arm, rows):
    sch=Scheduler(arm,0)
    for u,r in enumerate(rows,1):
        block=r["block"]
        check(len(block["risk"])==(32 if arm=="adaptive" and u<=384 else 0),"score length")
        for j in range(32):
            sch.take(block["risk"][j] if block["risk"] else None)
        check(sch.blocks[-1]==block,"schedule mismatch")
        check(r["update"]==u and r["physics_per_lane"]==sch.world_steps*512,"block clock")
        if u%8==0:
            check(sch.world_steps*512==expected_steps(arm,u),"physical budget")
    return sch


def prefix(root,arm,logs,seed,cp_hashes):
    if arm not in PARENTS:
        return None
    source,cut=PARENTS[arm]
    end=min(cut,len(logs))
    olddir=root.parent/"six"/"full"/source/str(seed)
    prev=read_rows(olddir/"progress.jsonl",end)
    keys=(*FIELDS,"auxiliary_loss","actor_loss","critic_loss","counts","totals","physics_steps")
    changed=[i+1 for i,(x,y) in enumerate(zip(prev,logs[:end],strict=True)) if any(x[k]!=y[k] for k in keys)]
    old=old_record(root,source)["learners"][str(seed)]["checkpoints"]
    different=[u for u,cp in cp_hashes.items() if u<=cut and cp["actor"]!=old[str(u)]["actor"]]
    return dict(parent=source,end=end,first_mismatch=changed[0] if changed else None,
                unequal_records=len(changed),different_actors=different)


def verify(root,arm,limit,trial=False):
    import torch
    torch.set_num_threads(1)
    p=design(root)
    base=root/("checks" if trial else "full")/arm
    ids=load(root/"full/preflight.json")["initial"]
    meta=load(base/"run.json")
    budget=meta["updates"]
    check(budget==(limit if trial else 512) and limit<=budget and limit%8==0,"budget")
    check(meta["seeds"]==list(SEEDS) and meta["method"]==arm and meta["worlds"]==4096,"cohort")
    check(meta["schema"]=="rf.stages.v1" and meta["cohort"]==0,"protocol")
    check(meta["source"]["source"]==p["programs"]["tools/rf_stage_train.py"] and
          meta["source"]["rule"]==p["programs"]["robofidelity/stages.py"],"stage signatures")
    ref=old_record(root,"high")
    check(all(meta[k]==ref[k] for k in ("device","torch","mjwarp","warp")) and meta["mj"]=="4.0.0","stack")
    check(meta["source"]["parent"]==ref["source"]["source"] and meta["source"]["signal"]==ref["source"]["rule"],
          "baseline source hashes")
    check(all(meta["source"][k]==v for k,v in ref["source"].items()
              if k not in ("source","rule","learner")),"frozen inputs")
    if arm=="adaptive":
        check(meta["calibration"]==load(root.parent/"six/full/learning/run.json")["calibration"],
              "calibration changed")
    rows=read_rows(base/"blocks.jsonl",limit)
    sch=check_blocks(arm,rows)
    final=limit==budget
    if final:
        done=load(base/"complete.json")
        check(done["run_sha"]==digest(base/"run.json") and
              done["blocks_sha"]==digest(base/"blocks.jsonl") and
              len((base/"blocks.jsonl").read_bytes().splitlines())==budget,"wave receipt")
        check(done["physics_hooks"] and all(v>0 for v in done["physics_hooks"].values()),"solver dispatch")
        ticks=(1,32,160,320,352,4096,4097,8192,8193,12288,12289,16384)
        check([x[0] for x in done["clock_checks"]]==[i for i in ticks if i<=32*budget],"timing probes")
        for i,fine,error in done["clock_checks"]:
            check(error<.00006 and fine==((i-1)%32 in sch.blocks[(i-1)//32]["fine"]),"step duration")
    milestones=sorted({1,*range(64,limit+1,64),*([limit] if final else [])})
    learners={}
    for seed in map(str,SEEDS):
        d=base/seed
        start=load(d/"start.json")
        check({k:start[k] for k in INITIAL}==ids[seed],"initial state")
        check(start["protocol"]["project"]=="RoboFidelity-stages-v1" and
              start["protocol"]["method"]==arm and start["seed"]==int(seed),"learner binding")
        logs=read_rows(d/"progress.jsonl",limit)
        sums=Counter()
        checkpoints={}
        for u,row in enumerate(logs,1):
            check((row["update"],row["policy_decisions"],row["feedback_steps"],row["optimizer_steps"],
                   row["physics_steps"])==(u,16384*u,163840*u,32*u,rows[u-1]["physics_per_lane"]),"clocks")
            sums.update(row["counts"])
            check(dict(sums)==row["totals"] and row["counts"]==rows[u-1]["counts"][seed],"event totals")
            if u not in milestones:
                continue
            path=d/f"update-{u:06d}.pt"
            h=digest(path)
            check(h==row["checkpoint"]["sha256"]==rows[u-1]["checkpoint"][seed],"checkpoint")
            cp=torch.load(path,weights_only=True,map_location="cpu")
            check(cp["seed"]==int(seed) and cp["update"]==u and cp["protocol"]==start["protocol"] and
                  cp["treatment"]=="coupled" and cp["source_files"]==meta["source"] and
                  all(cp[k]==start[k] for k in ("initial_sha256","schedule_sha256")),"checkpoint identity")
            opt=cp["optimizer"]["state"]
            check(len(opt)==17 and all(int(s["step"])==32*u for s in opt.values()),"Adam steps")
            checkpoints[u]=dict(actor=actor_sha(cp),checkpoint=h)
        if final:
            result=load(d/"result.json")
            check(result["actor_hash"]==done["actors"][seed]==checkpoints[budget]["actor"] and
                  result["status"]==("probe" if trial else "trained") and
                  len((d/"progress.jsonl").read_bytes().splitlines())==budget and
                  done["log_sha"][seed]==digest(d/"progress.jsonl"),"lane result")
        learners[seed]=dict(init=ids[seed],counts=dict(sums),checkpoints=checkpoints,
              prefix=prefix(root,arm,logs,seed,checkpoints),windows=[
                dict(end=u,**{k:st.mean(r[k] for r in logs[u-64:u]) for k in FIELDS},
                     **{k:sum(r["counts"][k] for r in logs[u-64:u]) for k in COUNTS})
                for u in range(64,limit+1,64)])
    report=dict(schema="rf.stage.record.v1",method=arm,update=limit,trial=trial,source=meta["source"],
          run=digest(base/"run.json"),design=digest(root/"design.json"),worlds=meta["worlds"],
          total_decisions=16384*limit*8,physics_per_lane=sch.world_steps*512,fine=sch.fine,
          forced=sum(len(b["forced"]) for b in sch.blocks),quota=[r["quota"] for r in sch.blocks],
          by_phase=[sum(r["quota"] for r in sch.blocks[i:i+128]) for i in range(0,limit,128)],
          timing={u:{k:rows[u-1][k] for k in ("from_loop_s","from_process_s")} for u in milestones},
          device=meta["device"],torch=meta["torch"],warp=meta["warp"],mjwarp=meta["mjwarp"],
          calibration_s=meta["calibration_s"],elapsed_s=rows[-1]["from_process_s"],learners=learners)
    if final:
        report.update(clock_checks=done["clock_checks"],loop_s=done["loop_s"],full_s=done["full_s"],
                      complete=digest(base/"complete.json"),logs=done["log_sha"],blocks=done["blocks_sha"])
    if final and not trial:
        time=load(root/"logs"/(arm+".time"))
        check(time["trainer"]==meta["source"]["source"] and time["launcher"]==p["programs"]["tools/rf_stage_wave.py"]
              and time["returncode"]==0 and time["process_s"]>=done["full_s"],"timing")
        report.update(process=time,elapsed_s=time["process_s"])
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--arm",choices=ORDER)
    parser.add_argument("--step",type=int,default=512)
    parser.add_argument("--trial",action="store_true")
    parser.add_argument("--baseline",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    check(__debug__ and bool(args.arm)!=args.baseline,"choose exactly one audit")
    data=baseline(args.root) if args.baseline else verify(args.root,args.arm,args.step,args.trial)
    save(args.out,data)
    print("verified",args.out.name,flush=True)
