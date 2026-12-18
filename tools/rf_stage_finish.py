"""Evaluate each audited policy batch once. Reuse only exact paired prefix batches."""
import argparse
import os
from pathlib import Path
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_eval as stage
from tools.rf_stage_queue import wait_for
from tools.rf_six_campaign import check, load
from tools.rf_six_evaluate import STEPS
from tools.rf_six_export import save
from tools.rf_six_finish import dispatch
from tools.rf_six_report import qualify_row
from robofidelity.six import digest
from robofidelity.stages import ORDER


def jobs():
    for i,u in enumerate((512,*STEPS[:-1])):
        for arm in ORDER[i:]+ORDER[:i]:
            yield arm,u


def score(root,arm,u,record,tmp):
    key=f"{arm}-{u}"
    data=root/"scores"/(key+".json")
    alias=data.with_suffix(".ref.json")
    timing=data.with_suffix(".time")
    script=ROOT/"tools/rf_stage_eval.py"
    if not data.exists():
        ref=stage.reference(root,arm,u,record)
        if ref is not None:
            if not alias.exists():
                save(alias,ref)
            check(not timing.exists() and load(alias)==ref,"conflicting reference")
            print("reuse",key,ref["parent"],flush=True)
            return dict(reused=True,sha256=digest(alias),equivalent_s=ref["equivalent_s"])
        check(not alias.exists() and not timing.exists(),"partial prior score")
        logfile=root/"logs"/(key+".log")
        dispatch(key,logfile,[script,root,arm,u,"--tmp",tmp])
        t=load(logfile.with_suffix(".status"))
        t["sha256"]=digest(data)
        save(timing,t)
    check(not alias.exists(),"conflicting results")
    t=load(timing)
    check(t["sha256"]==digest(data) and t["source"]==digest(script) and t["returncode"]==0,"score receipt")
    raw=load(data)
    check(raw["method"]==arm and raw["update"]==u and raw["matrix"]==stage.fixed.PANELS and
          raw["worlds"]==9216 and len(raw["rows"])==24 and raw["training_updates"]==0 and
          raw["script"]==digest(stage.fixed.__file__) and raw["runner"]==digest(stage.fixed.ev.__file__) and
          raw["locked_crosscheck"]==([0,9,18] if u==512 else []),"bad evaluation")
    for row in raw["rows"]:
        ck=record["learners"][str(row["seed"])]["checkpoints"][str(u)]
        check(all(row[k]==v for k,v in ck.items()),"wrong weights")
        qualify_row(row)
    return dict(reused=False,sha256=t["sha256"],equivalent_s=t["wall_s"],timer=digest(timing))


def finish(root,rc,tmp):
    stage.audit.design(root)
    print("waiting for training",len(list(jobs())),"batches",flush=True)
    print("training exit",wait_for(rc),flush=True)
    training=load(root/"full/finished.json")
    check(training["design"]==digest(root/"design.json"),"training design")
    records={}
    for arm,h in training["records"].items():
        path=root/"records"/f"{arm}-512.json"
        check(digest(path)==h,"training receipt")
        records[arm]=load(path)
    done={}
    failures=[]
    for arm,u in jobs():
        key=f"{arm}-{u}"
        if arm not in records:
            failures.append(key)
            continue
        try:
            done[key]=score(root,arm,u,records[arm],tmp)
        except Exception:
            traceback.print_exc()
            failures.append(key)
    save(root/"scores/finished.json",dict(design=training["design"],training=digest(root/"full/finished.json"),
        batches=done,failed=failures,ended=time.time(),source=digest(__file__),adapter=digest(stage.__file__)))
    print("finished",len(done),"including",sum(t["reused"] for t in done.values()),"reused",failures,flush=True)
    check(not failures and len(done)==64,"incomplete results")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--rc",type=Path,required=True)
    p.add_argument("--tmp",type=Path,default=Path("/dev/shm"))
    a=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run")
    finish(a.root.resolve(),a.rc,a.tmp)
