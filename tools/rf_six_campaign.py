"""Finite six-arm training campaign. A failed arm never replaces saved data."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from hashlib import sha256

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity.six import ARMS, SEEDS, Scheduler, digest, quota

TRAIN=ROOT/"tools/rf_six_train.py"
ORDER=("learning","periodic","high","low","event","random")
INITIAL=("initial_sha256","initial_state_sha256","schedule_sha256")


def check(value,message):
    if not value:
        raise ValueError(message)


def load(p):
    return json.loads(p.read_bytes())


def validate(folder,arm,updates,identities):
    result=load(folder/"complete.json")
    check(result["method"]==arm and result["seeds"]==list(SEEDS) and result["updates"]==updates,"identity")
    check(result["source"]["source"]==digest(TRAIN) and result["source"]["rule"]==
          digest(ROOT/"robofidelity/six.py"),"source changed")
    check(result["blocks_sha"]==digest(folder/"blocks.jsonl"),"blocks")
    sched=Scheduler(arm,result["cohort"])
    logs=[json.loads(x) for x in (folder/"blocks.jsonl").read_text().splitlines()]
    check(len(logs)==updates,"number of blocks")
    for u,row in enumerate(logs,1):
        b=row["block"]
        check(len(b["risk"])==(32 if arm in ("learning","event") else 0),"risk length")
        for j in range(32):
            sched.take(b["risk"][j] if b["risk"] else None)
        check(sched.blocks[-1]==b and row["update"]==u and row["physics_per_lane"]==sched.world_steps*512,"budget replay")
    for s in SEEDS:
        d=folder/str(s)
        start=load(d/"start.json")
        ident={k:start[k] for k in INITIAL}
        check(ident==identities.setdefault(str(s),ident),"different initialization")
        check(start["seed"]==s and start["protocol"]["method"]==arm,"method mismatch")
        check(digest(d/"progress.jsonl")==result["log_sha"][str(s)],"training record")
        meta=[json.loads(line) for line in (d/"progress.jsonl").read_text().splitlines()]
        check(len(meta)==updates,"truncated")
        for i,r in enumerate(meta,1):
            check((r["update"],r["optimizer_steps"],r["policy_decisions"],r["feedback_steps"],r["physics_steps"])
                  ==(i,32*i,16384*i,163840*i,512*50*(32+quota(arm))*i),"counter mismatch")
            check(r["counts"]==logs[i-1]["counts"][str(s)],"counts")
            if i in (1,updates) or i%64==0:
                h=digest(d/f"update-{i:06d}.pt")
                check(h==r["checkpoint"]["sha256"]==logs[i-1]["checkpoint"][str(s)],"checkpoint")
        check(load(d/"result.json")["actor_hash"]==result["actors"][str(s)],"actor")
    return dict(arm=arm,updates=updates,source=result["source"],loop_s=result["loop_s"],
                full_s=result["full_s"],actor=result["actors"],records=digest(folder/"complete.json"),
                log=result["log_sha"],schedule_hash=result["blocks_sha"],
                fine_ticks=sched.fine,forced=sum(len(b["forced"]) for b in sched.blocks),
                warning_windows=sum(x["warn_any"] for r in logs for x in r["counts"].values()))


def preflight(base):
    import torch
    ids={}
    checks=[validate(base/("verify-"+a),a,12 if a in ("learning","high") else 2,ids) for a in ARMS]
    solo=base/"reference"
    group=base/"verify-high"/"8441"
    check({k:load(solo/"start.json")[k] for k in INITIAL}==ids["8441"],"reference initialization")
    def read(p):
        return torch.load(p/"update-000012.pt",weights_only=True,map_location="cpu")
    def same(a,b):
        if isinstance(a,torch.Tensor):
            return a.dtype==b.dtype and torch.equal(a,b)
        if isinstance(a,dict):
            return set(a)==set(b) and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)):
            return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    left,right=read(solo),read(group)
    keys=("actor","critic","logstd","aux","optimizer","rng","cuda_rng","episode_serial","previous_gyro")
    matches={k:same(left[k],right[k]) for k in keys}
    check(all(matches.values()),"solo vs shared fields disagree: "+str(matches))
    a,b=([json.loads(x) for x in (p/"progress.jsonl").read_text().splitlines()] for p in (solo,group))
    fields=("counts","totals","mean_reward","grad_norm","speed_mae","actor_loss","critic_loss","auxiliary_loss")
    check(len(a)==len(b)==12 and all(all(x[k]==y[k] for k in fields) for x,y in zip(a,b)),"reference log drift")
    check(a[-1]["totals"]["partial"]>0,"no asynchronous resets")
    return dict(pilot=checks,initial=ids,solo_seed=8441,reference_sha=digest(solo/"result.json"),
                paired_fields=matches,paired_metrics=fields,planned_truncations=a[-1]["totals"]["partial"],
                warning="Concurrent short checks only. Excluded from long training.")


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base",type=Path)
    cli.add_argument("--start",action="store_true")
    args=cli.parse_args()
    base=args.base.resolve()
    check(os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent campaign only")
    t=preflight(base)
    print("VERIFIED",t["paired_fields"],t["planned_truncations"],flush=True)
    if not args.start:
        return
    dest=base/"full"
    dest.mkdir(exist_ok=False)
    def emit(key,record):
        with (dest/(key+".json")).open("x",encoding="utf8") as f:
            json.dump(record,f,indent=2,allow_nan=False)
            f.write("\n")
    emit("preflight",t)
    emit("campaign",dict(order=ORDER,seeds=SEEDS,engine=digest(TRAIN),launcher=digest(__file__),
                         update_count=512,started=time.time()))
    failed=[]
    for arm in ORDER:
        before=time.perf_counter()
        print("START",arm,time.time(),flush=True)
        with (dest/(arm+".log")).open("xb") as f:
            code=subprocess.call([sys.executable,"-B","-u",str(TRAIN),"--out",str(dest/arm),
                                  "--arm",arm,"--updates","512"],stdout=f,stderr=subprocess.STDOUT)
        elapsed=time.perf_counter()-before
        if code:
            failed.append(arm)
            emit(arm+"-failed",dict(returncode=code,seconds=elapsed))
            print("FAILED",arm,code,flush=True)
            continue
        record=validate(dest/arm,arm,512,t["initial"])
        emit(arm+"-verified",dict(**record,process_s=elapsed))
        print("VALIDATED",arm,round(elapsed,3),flush=True)
    emit("finished",dict(failed=failed,ended=time.time()))
    check(not failed,"incomplete cohort(s)")


if __name__=="__main__":
    main()
