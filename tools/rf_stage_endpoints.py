"""Final checkpoints only. Intermediate gates are separate in the full stage report."""
from pathlib import Path
import argparse
import json
import statistics as st
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_report as study
from tools.rf_six_campaign import check,load
from tools.rf_six_export import save
from robofidelity.stages import REUSE,ORDER,SEEDS
from robofidelity.six import digest

BASE=ROOT/"data/stages"


def endpoints(base=BASE):
    done=load(base/"full/finished.json")
    check(done["design"]==digest(study.DESIGN) and not done["failed"] and set(done["records"])==set(ORDER),
          "campaign incomplete")
    rows={}
    methods={}
    for arm in (*REUSE,*ORDER):
        if arm in REUSE:
            r=study.historical(arm)
            z,seconds=study.old.evaluate(study.old.BASE,r,512)
            binding=load(study.DESIGN)["reuse"][arm]["evals"]["512"]
        else:
            path=base/"records"/f"{arm}-512.json"
            check(digest(path)==done["records"][arm],"bad record")
            r=study.training(path,arm)
            path=base/"scores"/f"{arm}-512.json"
            t=load(path.with_suffix(".time"))
            binding=digest(path)
            check(binding==t["sha256"] and t["job"]==arm+"-512","score binding")
            z,seconds=study.fresh(load(path),t,r,512)
        check(set(z)==set(SEEDS),"seed count")
        rows[arm]=z
        methods[arm]=dict(train_s=r["elapsed_s"],endpoint_s=seconds,sha256=binding,
          steps=r["physics_per_lane"],passed=sum(v["passed"] for v in z.values()),
          falls=sum(v["fall"] for v in z.values()),per_seed=z,
          success_pct=100*st.mean(v["passed"] for v in z.values())/960,
          fall_pct=100*st.mean(v["fall"] for v in z.values())/1152,
          hits=sum(v["attained"] for v in z.values()))
    pairs={}
    for a,b in (*study.SAME_COST,*[(a,"high") for a in ORDER]):
        left,right=methods[a],methods[b]
        equal=left["steps"]==right["steps"]
        if (a,b) in study.SAME_COST:check(equal,"budget")
        pairs[a+"-"+b]=dict(**study.old.compare(rows[a],rows[b]),equal_steps=equal,
          train_saving_pct=100*(1-left["train_s"]/right["train_s"]))
    return dict(schema="rf.stage.endpoint.v1",update=512,methods=methods,pairs=pairs,
                warning="One evaluation point per seed. No confirmation time or time-to-quality inference.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,default=BASE)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    summary=endpoints(a.base)
    path=a.base/"endpoints.json"
    if a.write:save(path,summary)
    else:check(load(path)==json.loads(json.dumps(summary)),"stale endpoints")
    for arm,z in summary["methods"].items():
        print(arm,round(z["train_s"],1),round(z["success_pct"],2),round(z["fall_pct"],2),z["hits"])
