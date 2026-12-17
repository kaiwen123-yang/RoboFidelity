"""Read an active wave up to a matched checkpoint, or verify and archive a full wave."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import os
import statistics as st
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_six_campaign as camp
from robofidelity.six import ARMS, SEEDS, digest, quota, Scheduler
from tools.rf_six_campaign import check, load

FIELDS=("mean_reward","speed_mae","abs_lateral","heading_mae","grad_norm","actor_delta")
COUNTS=("falls","joint_limit_events","warn_any","warn_solver","warn_linesearch",
        "warn_other","complete","partial","exchange_events","locked_windows","supported")


def save(path,value):
    with path.open("x",encoding="utf8",newline="\n") as f:
        json.dump(value,f,ensure_ascii=False,indent=1,allow_nan=False)
        f.write("\n")


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def read_rows(path,limit):
    with path.open("rb") as stream:
        return [json.loads(next(stream)) for _ in range(limit)]


def summarize(base,arm,limit):
    import torch
    torch.set_num_threads(1)
    root=base/arm
    common=load(base/"preflight.json")["initial"]
    spec=load(root/"run.json")
    check(spec["updates"]==512 and spec["method"]==arm and spec["seeds"]==list(SEEDS),"wave")
    check(spec["source"]["source"]==digest(camp.TRAIN) and
          spec["source"]["rule"]==digest(ROOT/"robofidelity/six.py"),"source changed")
    if limit==512:
        verified=load(base/(arm+"-verified.json"))
        receipt=camp.validate(root,arm,512,common)
        check(all(verified[k]==v for k,v in receipt.items()),"receipt drift")
    rows=read_rows(root/"blocks.jsonl",limit)
    schedule=Scheduler(arm,spec["cohort"])
    for u,row in enumerate(rows,1):
        b=row["block"]
        for j in range(32):
            schedule.take(b["risk"][j] if b["risk"] else None)
        check(row["update"]==u and schedule.world_steps*512==row["physics_per_lane"] and
              schedule.blocks[-1]==b,"invalid precision decisions")
    milestones=[1,*range(64,limit+1,64)]
    report=dict(schema="rf.six.progress.v1",method=arm,update=limit,run=digest(root/"run.json"),
                source=spec["source"],device=spec["device"],torch=spec["torch"],mjwarp=spec["mjwarp"],
                warp=spec["warp"],worlds=spec["worlds"],calibration_s=spec["calibration_s"],
                total_decisions=limit*len(SEEDS)*16384,physics_per_lane=schedule.world_steps*512,
                fine_total=schedule.fine,forced=sum(len(b["forced"]) for b in schedule.blocks),
                fine_by_position=[sum(j in b["fine"] for b in schedule.blocks) for j in range(32)],
                first_schedule=schedule.blocks[0]["fine"],last_schedule=schedule.blocks[-1]["fine"],
                timing={u:{k:rows[u-1][k] for k in ("from_loop_s","from_process_s")} for u in milestones},
                elapsed_s=rows[-1]["from_process_s"],learners={})
    for s in SEEDS:
        folder=root/str(s)
        init=load(folder/"start.json")
        check(all(init[k]==v for k,v in common[str(s)].items()),"changed initial conditions")
        logs=read_rows(folder/"progress.jsonl",limit)
        totals=Counter()
        for u,row in enumerate(logs,1):
            totals.update(row["counts"])
            check(row["totals"]==dict(totals) and row["counts"]==rows[u-1]["counts"][str(s)],"counts")
            check((row["update"], row["policy_decisions"],row["physics_steps"],row["feedback_steps"],
                   row["optimizer_steps"])==(u,u*16384,512*50*(32+quota(arm))*u,u*163840,u*32),"clocks")
        checkpoints={}
        for u in milestones:
            p=folder/f"update-{u:06d}.pt"
            h=digest(p)
            check(h==rows[u-1]["checkpoint"][str(s)]==logs[u-1]["checkpoint"]["sha256"],"checksum")
            cp=torch.load(p,weights_only=True,map_location="cpu")
            check(cp["protocol"]==init["protocol"] and cp["seed"]==s and cp["update"]==u and
                  cp["initial_sha256"]==init["initial_sha256"] and cp["schedule_sha256"]==init["schedule_sha256"],
                  "wrong training state")
            opt=cp["optimizer"]["state"]
            check(len(opt)==17 and all(int(d["step"])==u*32 for d in opt.values()),"optimizer")
            a=hashlib.sha256()
            for k,tensor in sorted(cp["actor"].items()):
                check(torch.isfinite(tensor).all().item(),"nonfinite actor")
                a.update(k.encode())
                a.update(tensor.contiguous().numpy().tobytes())
            checkpoints[u]=dict(actor=a.hexdigest(),checkpoint=h)
            if u==512:
                check(a.hexdigest()==verified["actor"][str(s)],"wrong actor")
        report["learners"][s]=dict(init=common[str(s)],checkpoints=checkpoints,counts=dict(totals),
                last32={k:st.mean(r[k] for r in logs[-32:]) for k in FIELDS},
                windows=[dict(end=i,**{k:st.mean(r[k] for r in logs[i-64:i]) for k in ("mean_reward","speed_mae")},
                    **{k:sum(r["counts"][k] for r in logs[i-64:i]) for k in COUNTS}) for i in milestones[1:]])
    if limit==512:
        report.update(verified=verified,elapsed_s=verified["process_s"])
    return report


def archive(base,arm,dest):
    names=[f"{arm}-verified.json",f"{arm}/blocks.jsonl",f"{arm}/complete.json",f"{arm}/run.json"]
    for s in SEEDS:
        names.extend(f"{arm}/{s}/"+k for k in ("start.json","progress.jsonl","result.json"))
        names.extend(f"{arm}/{s}/update-{i:06d}.pt" for i in (1,*range(64,513,64)))
    check(all((base/p).is_file() and not (base/p).is_symlink() for p in names),"missing training artifact")
    check(not dest.exists(),"refuse to overwrite")
    tmp=dest.with_suffix(".partial")
    with tmp.open("xb") as stream:
        subprocess.run(["tar","--zstd","--owner=0","--group=0","--numeric-owner","-cf","-",*names],
                       cwd=base,stdout=stream,check=True)
    contents=subprocess.check_output(["tar","--zstd","-tf",str(tmp)],text=True)
    check(contents.splitlines()==names,"unexpected tar contents")
    tmp.replace(dest)
    return dict(name=dest.name,bytes=dest.stat().st_size,sha256=filehash(dest),files=len(names))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--arm",choices=ARMS,required=True)
    p.add_argument("--step",type=int,choices=tuple(range(64,513,64)),default=512)
    p.add_argument("--pack",action="store_true")
    a=p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    a.out.mkdir(exist_ok=True,parents=True)
    r=summarize(a.base,a.arm,a.step)
    if a.pack:
        check(a.step==512,"pack finished jobs only")
        r["archive"]=archive(a.base,a.arm,a.out/(a.arm+".tar.zst"))
    save(a.out/f"{a.arm}-{a.step}.json",r)
    print(a.arm,a.step,r["elapsed_s"],r["forced"],r.get("archive"),flush=True)
