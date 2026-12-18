"""Reconcile per-update training receipts with the frozen full-horizon evaluation reader.

The score process sees a separate, explicit unit conversion. Its run and scores
directories point at the original files. No weight, source pin, timing record,
selection rule or pre-registered training protocol is edited.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_campaign as campaign
from tools.rf_behavior_audit import POINTS,read_rows
from tools.rf_world_state import check,load,digest,save
from robofidelity.behavior import substeps

ORIGINAL_EVALUATION=campaign.evaluate
FIRST="c01-high"


def reconcile(arm,per_update,steps):
    check(per_update==substeps(arm,1),"wrong receipt units")
    check(len(steps)==512 and all(v==substeps(arm,i)==per_update*i for i,v in enumerate(steps,1)),
          "incomplete or inconsistent physical clock")
    return steps[-1]


def verify(root,wave,record):
    spec=load(root/"design.json")["waves"][wave]
    base=root/"run"/wave
    check(record["method"]==spec["arm"] and record["seeds"]==spec["seeds"]
          and record["cohort"]==spec["cohort"] and record["clock"]["rc"]==0,"wrong wave")
    check(record["design"]==digest(root/"design.json") and record["run"]==digest(base/"run.json")
          and record["blocks"]==digest(base/"blocks.jsonl") and record["audit"]==digest(ROOT/"tools/rf_behavior_audit.py"),
          "unbound record")
    check(record["total_decisions"]==8*512*512*32 and record["archive"]["files"]==104,"incomplete archive")
    arm=record["method"]
    blocks=read_rows(base/"blocks.jsonl",512)
    steps=[b["physical_steps"] for b in blocks]
    total=reconcile(arm,record["physics"],steps)
    check([b["update"] for b in blocks]==list(range(1,513)),"order")
    for s in map(str,record["seeds"]):
        log=base/s/"progress.jsonl"
        check(record["logs"][s]==digest(log),"log changed")
        rows=read_rows(log,512)
        check(all(a["update"]==j and a["physics_steps"]==steps[j-1] and a["optimizer_steps"]==32*j
              and a["policy_decisions"]==16384*j for j,a in enumerate(rows,1)),"learner clock")
        for u in POINTS:
            check(record["learners"][s]["checkpoints"][str(u)]["checkpoint"]==
                  rows[u-1]["checkpoint"]["sha256"]==blocks[u-1]["checkpoint"][s],"checkpoint provenance")
    return total


def view(root,w,record):
    target=root/"evaluation"
    target.mkdir(exist_ok=True)
    for k in ("records","log"):(target/k).mkdir(exist_ok=True)
    for k in ("design.json","scores","run"):
        link=target/k
        if not link.exists():link.symlink_to("../"+k,target_is_directory=k!="design.json")
        check(link.is_symlink() and link.resolve()==(root/k).resolve(),"incorrect evaluation view")
    source=root/"records"/(w+".json")
    out=target/"records"/source.name
    check(load(source)==record,"unexpected input")
    if not out.exists():
        total=verify(root,w,record)
        meta=dict(original=digest(source),adapter=digest(__file__),physics_per_update=record["physics"],
                  updates=512,physics_per_learner=total,physics_all=8*total)
        save(out,dict(record,physics=total,conversion=meta))
        print(campaign.clock(),"verified per-policy units",w,record["physics"],total,digest(out),flush=True)
    converted=load(out)
    conv=converted["conversion"]
    check(conv==dict(original=digest(source),adapter=digest(__file__),physics_per_update=record["physics"],
                     updates=512,physics_per_learner=substeps(record["method"],512),
                     physics_all=substeps(record["method"],512)*8) and
          converted==dict(record,physics=record["physics"]*512,conversion=conv),"converted record")
    return target,converted


def evaluate(root,w,record,u):
    target,converted=view(root,w,record)
    return ORIGINAL_EVALUATION(target,w,converted,u)


def handoff(root):
    plan=load(root/"design.json")
    campaign.pins(root,plan)
    control=root.parent/"log/rfb_long.rc"
    issue=root/"log"/(FIRST+"-512.log")
    record=root/"records"/(FIRST+".json")
    check(control.is_file() and int(control.read_text())!=0,"previous queue still active or already successful")
    check(issue.is_file() and issue.read_text().strip().endswith("ValueError: record drift"),"unexpected failure")
    check(not (root/"scores"/(FIRST+"-512.json")).exists() and not (root/"analysis"/(FIRST+".json")).exists(),
          "unexpected existing scores")
    original=load(record)
    check(original["method"]=="high" and original["physics"]!=substeps("high",512),"not a unit error")
    target,_=view(root,FIRST,original)
    save(target/"handoff.json",dict(design=digest(root/"design.json"),previous_rc=int(control.read_text()),
         reason="physics per learner per update vs cumulative at 512",failure_log=digest(issue),
         original=digest(record),converted=digest(target/"records"/record.name),adapter=digest(__file__),
         started=time.time()))
    print(campaign.clock(),"preserving",FIRST,"resuming with full original evaluation",flush=True)


def resume(root):
    import fcntl
    with (root/"receipt.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (root/"evaluation/handoff.json").exists():handoff(root)
        saved=load(root/"evaluation/handoff.json")
        check(saved["adapter"]==digest(__file__) and saved["design"]==digest(root/"design.json"),
              "different handoff")
        with patch.object(campaign,"evaluate",evaluate):
            campaign.campaign(root)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    args=cli.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"isolated")
    resume(args.root.resolve())
