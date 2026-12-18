"""Run one E12 batch, or certify a bit-identical historical policy batch."""
from __future__ import annotations
import argparse
import inspect
import os
from pathlib import Path
import sys
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_six_evaluate as fixed
from tools import rf_stage_audit as audit
from tools.rf_six_campaign import check,load
from tools.rf_six_export import save
from robofidelity.six import digest
from robofidelity.stages import PARENTS, ORDER, SEEDS, expected_steps


def loader():
    """Keep all checkpoint and optimizer assertions, adjust the cumulative clock only."""
    src=inspect.getsource(fixed.inputs)
    guard="512*50*(32+quota(arm))*step"
    check(src.count(guard)==1,"evaluation adapter drift")
    scope=dict(vars(fixed),expected_steps=expected_steps)
    exec(compile(src.replace(guard,"expected_steps(arm,step)"),"<stage-weights>","exec"),scope)
    return scope["inputs"]


def reusable(arm,u,record,original):
    if arm not in PARENTS or u>PARENTS[arm][1] or original["method"]!=PARENTS[arm][0]:
        return False
    for k in map(str,SEEDS):
        current=record["learners"][k]
        prior=original["learners"][k]
        prefix=current["prefix"]
        if (not prefix or prefix["parent"]!=original["method"] or prefix["end"]<u
                or (prefix["first_mismatch"] or 513)<=u or any(i<=u for i in prefix["different_actors"])
                or current["init"]!=prior["init"] or
                current["checkpoints"][str(u)]["actor"]!=prior["checkpoints"][str(u)]["actor"]):
            return False
    return True


def reference(root,arm,u,record):
    if arm not in PARENTS or u>PARENTS[arm][1]:
        return None
    parent=PARENTS[arm][0]
    prior=audit.old_record(root,parent)
    if not reusable(arm,u,record,prior):
        return None
    score=root.parent/"six"/"scores"/f"{parent}-{u}.json"
    data=load(score)
    timer=load(score.with_suffix(".time"))
    check(digest(score)==timer["sha256"]==load(root/"design.json")["reuse"][parent]["evals"][str(u)],
          "old evaluation changed")
    check(data["matrix"]==fixed.PANELS and data["configuration"]==fixed.ev.inputs(ROOT/"assets/go2")[1]
          and data["method"]==parent and data["update"]==u and data["solver"]=="fixed"
          and data["worlds"]==9216 and data["training_updates"]==0 and len(data["rows"])==24,
          "different panel or fixture")
    check(data["script"]==digest(fixed.__file__)==timer["source"] and timer["returncode"]==0 and
          data["runner"]==digest(fixed.ev.__file__) and data["gpu"]==record["device"] and
          all(data[k]==record[k] for k in ("torch","mjwarp","warp")),"different runner")
    bound={s:record["learners"][s]["checkpoints"][str(u)] for s in map(str,SEEDS)}
    for row in data["rows"]:
        check(row["actor"]==bound[str(row["seed"])]["actor"],"different policy")
    return dict(schema="rf.stage.reference.v1",method=arm,update=u,parent=parent,sha256=digest(score),
                equivalent_s=timer["wall_s"],new_simulation_s=0,checkpoints=bound,adapter=digest(__file__))


def run(root,arm,u,tmp):
    audit.design(root)
    record=root/"records"/f"{arm}-512.json"
    check(digest(record)==load(root/"full/finished.json")["records"][arm],"unapproved weight set")
    path=root/"scores"/f"{arm}-{u}.json"
    check(not path.exists() and not path.with_suffix(".ref.json").exists(),"already evaluated")
    with patch.object(fixed,"inputs",loader()):
        fixed.evaluate(root/"full",arm,u,path,tmp,(0,9,18) if u==512 else ())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("arm",choices=ORDER)
    p.add_argument("update",type=int,choices=fixed.STEPS)
    p.add_argument("--tmp",type=Path,default=Path("/dev/shm"))
    p.add_argument("--check-only",type=Path,help="validate active snapshot against its audit; no simulation")
    a=p.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent run")
    if a.check_only:
        os.environ["CUDA_VISIBLE_DEVICES"]="-1"
        audit.design(a.root)
        record=load(a.check_only)
        meta=loader()(a.root/"full",a.arm,a.update)
        ref=reference(a.root,a.arm,a.update,record)
        check(all(all(m[k]==v for k,v in record["learners"][str(m["seed"])]["checkpoints"]
                      [str(a.update)].items()) for m,_ in meta),"weight mismatch")
        print(a.arm,a.update,len(meta),"equal batch",ref and ref["parent"])
    else:
        run(a.root.resolve(),a.arm,a.update,a.tmp)
