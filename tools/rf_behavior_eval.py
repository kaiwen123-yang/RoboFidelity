"""Fixed full-physics independent E12 evaluation, with only the checkpoint loader adapted."""
import argparse
from pathlib import Path
import sys
import os
import hashlib
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_six_evaluate as evaluator,rf_six_report as scoring
from tools.rf_world_state import check,digest,save,load
from tools.rf_behavior_audit import POINTS,checkpoint
from robofidelity.behavior import substeps

PIN="c56ee505978077f8cfda4e965727b494622fe0b74f513ef79c29b6fb07e45537"


def policies(path,record,step):
    import torch as t
    result=[]
    for seed in record["seeds"]:
        learner=record["learners"][str(seed)]
        ck=learner["checkpoints"][str(step)]
        folder=path/str(seed)
        check(digest(folder/f"update-{step:06d}.pt")==ck["checkpoint"],"checkpoint drift")
        cp=checkpoint(folder,step)
        check(cp["seed"]==seed and cp["update"]==step and cp["arm"]=="keep_avg" and
              cp["treatment"]=="coupled" and cp["protocol"]["method"]==record["method"] and
              cp["protocol"]["updates"]==512 and cp["initial_sha256"]==learner["init"]["initial_sha256"],
              "actor identity")
        h=hashlib.sha256()
        for k,v in sorted(cp["actor"].items()):
            check(bool(t.isfinite(v).all()),"nonfinite")
            h.update(k.encode());h.update(v.contiguous().numpy().tobytes())
        check(h.hexdigest()==ck["actor"],"policy hash")
        result.append((dict(seed=seed,method=record["method"],update=step,**ck),cp["actor"]))
    return result


def summarize(data,record,step):
    check(data["matrix"]==evaluator.PANELS and data["script"]==PIN and
          data["runner"]==digest(evaluator.ev.__file__) and data["worlds"]==9216 and
          data["physics_steps"]==552960000 and data["training_updates"]==0 and
          data["solver"]=="fixed" and data["method"]==record["method"] and data["update"]==step and
          data["locked_crosscheck"]==([0,9,18] if step==512 else []),"evaluation coverage")
    controls={s:dict(passed=0,fall=0,joint_limit=0,nonfinite=0,warnings=0,
                     unfinished=0,before=0,settle=0,restart=0,exchange=0) for s in record["seeds"]}
    order=[(p,s) for p in evaluator.PANELS for s in record["seeds"]]
    for (panel,s),row in zip(order,data["rows"],strict=True):
        scoring.qualify_row(row)
        ck=record["learners"][str(s)]["checkpoints"][str(step)]
        check((row["panel"],row["seed"],row["method"],row["update"])==(panel,s,record["method"],step)
              and all(row[k]==v for k,v in ck.items()),"score binding")
        q=controls[s];q[panel]=row["strict"];q["passed"]+=row["strict"]
        for k in ("fall","joint_limit","nonfinite","warnings"):q[k]+=row["all384"][k]
        bits=(1<<320)-1
        for k,field in (("full","unfinished"),("before","before"),("dense_settled","settle"),
                        ("speed","restart"),("progress","restart"),("position_ok","restart"),("exchange_joint","exchange")):
            gate=scoring.mask(row,k)
            q[field]+=(bits&~gate).bit_count()
            bits &=gate
    for q in controls.values():
        q["attained"]=scoring.passing([q[k] for k in evaluator.PANELS],q["fall"]) and not(q["joint_limit"] or q["nonfinite"])
        check(sum(q[k] for k in ("passed","unfinished","before","settle","restart","exchange"))==960,"coverage")
    return controls


def run(root,wave,step,check_old=False):
    check(digest(evaluator.__file__)==PIN,"evaluator drift")
    if check_old:
        prior=root.parent/"six"
        record=load(prior/"records/high-512.json")
        path=prior/"full/high"
        record["seeds"]=list(range(8441,8449))
        dest=root/"checks/prior-512.json"
    else:
        record=load(root/"records"/(wave+".json"))
        path=root/"run"/wave
        check(record["design"]==digest(root/"design.json") and record["physics"]==substeps(record["method"],512),
              "record drift")
        dest=root/"scores"/f"{wave}-{step}.json"
    check(not dest.exists(),"already evaluated")
    def loader(base,arm,u):
        check(arm==record["method"] and u==step,"wrong checkpoint")
        return policies(path,record,step)
    with patch.object(evaluator,"inputs",loader):
        evaluator.evaluate(path,record["method"],step,dest,Path("/dev/shm"),(0,9,18) if step==512 else ())
    raw=load(dest)
    rows=summarize(raw,record,step)
    if check_old:
        original=load(prior/"scores/high-512.json")
        check(original["rows"]==raw["rows"],"reference E12 differs")
        save(root/"checks/prior-eval.json",dict(verified=True,rows=len(rows)*3,worlds=raw["worlds"],
             original=digest(prior/"scores/high-512.json"),repeated=digest(dest),matched="all per-case rows and hashes",
             program=digest(__file__)))
    print("scored",wave,step,sum(r["passed"] for r in rows.values()),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("wave")
    cli.add_argument("step",type=int,choices=POINTS)
    cli.add_argument("--check-old",action="store_true")
    a=cli.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"independent")
    run(a.root,a.wave,a.step,a.check_old)
