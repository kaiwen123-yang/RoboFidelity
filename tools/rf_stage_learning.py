"""Endpoint plus all-panel stage accounting with censoring and ordered failure decomposition."""
from collections import Counter
from pathlib import Path
import argparse
import json
import statistics as ss
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_stage_report as report
from tools.rf_six_report import mask,first_pair
from tools.rf_six_campaign import check,load
from tools.rf_six_export import save
from robofidelity.stages import ORDER,REUSE,SEEDS

BASE=ROOT/"data/stages"
STEPS=report.STEPS
GATES=("full","before","dense_settled","speed","progress","position_ok","exchange_joint")


def first_failure(rows):
    """Exclusive first unmet condition, prior to interpreting mechanisms."""
    totals=Counter()
    for r in rows:
        remaining=(1<<320)-1
        for k in GATES:
            valid=mask(r,k)
            totals[k]+=(remaining&~valid).bit_count()
            remaining&=valid
        totals["pass"]+=remaining.bit_count()
    check(sum(totals.values())==7680,"all strict cases")
    return dict(totals)


def digest_curves(base):
    full,flat=report.summarize(base)
    report.old.output(base,full,flat,False)
    endpoints=load(base/"endpoints.json")
    cases={(v["method"],v["update"],v["seed"]):v for v in flat}
    check(len(cases)==896,"observation count")
    groups={}
    horizon=min(r["train_and_eval_s"] for r in full["groups"].values())
    for method,v in full["groups"].items():
        data={}
        for step in STEPS:
            rows=[cases[method,step,i] for i in SEEDS]
            data[step]=dict(strict=sum(x["passed"] for x in rows),fall=sum(x["fall"] for x in rows),
                hit=sum(x["attained"] for x in rows),
                qualified=[i for i in SEEDS if cases[method,step,i]["attained"]],
                safety={k:sum(x[k] for x in rows) for k in ("joint_limit","nonfinite","warnings")},
                by_panel={k:sum(x[k] for x in rows) for k in report.PANELS})
        check(data[512]["strict"]==endpoints["methods"][method]["passed"] and
              data[512]["fall"]==endpoints["methods"][method]["falls"],"old endpoint changed")
        path=(report.old.BASE/"evaluation" if method in REUSE else base/"scores")/(method+"-512.json")
        failed=first_failure(load(path)["rows"])
        check(failed["pass"]==data[512]["strict"],"accounting")
        first=[];confirm=[];details={}
        for s in SEEDS:
            curve=[t for t in STEPS if cases[method,t,s]["attained"]]
            pair=first_pair({t:t in curve for t in STEPS})
            check(pair==v["hits"][s],"first passing pair")
            clock=v["first_and_confirmation_s"][s]
            details[s]=dict(hits=curve,first=pair[0] if pair else None,confirmed=pair[1] if pair else None,
                            times_s=clock,retained_at_512=bool(pair and 512 in curve))
            first.append(min(clock[0],horizon) if clock else horizon)
            confirm.append(min(clock[1],horizon) if clock else horizon)
        groups[method]=dict(curve=data,seeds=details,failure=failed,
             first_rmst_s=ss.mean(first),confirmed_rmst_s=ss.mean(confirm),
             passed_once=sum(bool(r["hits"]) for r in details.values()),confirmed=v["confirmed"],
             passed_end_pair=sum(cases[method,448,k]["attained"] and cases[method,512,k]["attained"] for k in SEEDS),
             retained_at_512=sum(r["retained_at_512"] for r in details.values()),
             new_eval_s=v["new_eval_s"],train_s=v["train_s"],equal_cost_s=v["train_and_eval_s"])
    return dict(schema="rf.stage.learning.v1",horizon_s=horizon,groups=groups,
        policies=8*len(groups),actual_eval_s=sum(v["new_eval_s"] for v in groups.values()),
        new_train_s=sum(groups[k]["train_s"] for k in ORDER),
        censored=sum(8-v["confirmed"] for v in groups.values()),reused=full["reused_batches"])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--base",type=Path,default=BASE)
    a.add_argument("--write",action="store_true")
    p=a.parse_args()
    r=digest_curves(p.base)
    if p.write:save(p.base/"learning.json",r)
    else:check(load(p.base/"learning.json")==json.loads(json.dumps(r)),"learning tables")
    for k,v in r["groups"].items():
        print(k,v["passed_once"],v["confirmed"],v["passed_end_pair"],
              [round(x["strict"]/76.8,1) for x in v["curve"].values()])
