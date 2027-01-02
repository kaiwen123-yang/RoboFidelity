"""Recompute crossed-trajectory effects per parent and combine only disjoint, completed blocks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import math

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_fork02 as study
from tools.rf_pool import check,read,sha
from tools.rf_drift29 import receipt

FIELDS=("success","unsafe","reward","actor_error","panel1_success","panel1_unsafe")


def compact(raw):
    """The original traces and network tensors remain in the release. Keep exact paired trial statistics."""
    data=[]
    for row in sorted(raw["outcomes"],key=lambda r:(r["future"],r["order"])):
        record=[]
        for name in study.trial.NAMES:
            v=row["choices"][name]
            check(tuple(x["result"]["scenario"] for x in v["raw"])==study.PANELS,"signed panel list")
            front=v["raw"][0]["result"]
            record.append([v["success"],v["unsafe"],v["reward"],v["actor_error"],front["success"],front["unsafe"]])
        data.append(record)
    return dict(values=data,bin=raw["predicted_bin"])


def expand(info):
    trials=[]
    check(len(info["values"])==4,"crossed alternatives")
    for i,group in enumerate(info["values"]):
        row={}
        for name,vals in zip(study.trial.NAMES,group,strict=True):
            ok,unsafe,reward,dist,x,y=vals
            first,second=(x,y),(ok-x,unsafe-y)
            panels=[]
            for (success,bad),scenario in zip((first,second),study.PANELS,strict=True):
                check(0<=success<=48 and 0<=bad<=48 and bad+success<=48,"native panel")
                panels.append(dict(result=dict(success=success,unsafe=bad,scenario=scenario,trials=48)))
            row[name]=dict(success=ok,unsafe=unsafe,reward=reward,actor_error=dist,raw=panels)
        trials.append(dict(choices=row,future=i//2,order=i%2))
    return dict(cases=96,predicted_bin=info["bin"],outcomes=trials)


def collect(root,name):
    d=root/name
    reg=read(ROOT/f"data/review02/{name}.json")
    end=read(d/"lanes-complete.json")
    check(end["plan"]==reg["plan"]==sha(d/"plan.json") and reg==read(d/"registration.json")
          and end["states"].keys()==reg["jobs"].keys() and set(end["states"].values())=={"done"},
          "complete block")
    all_rows={}
    for key,j in reg["jobs"].items():
        if j["kind"]!="summary":
            continue
        prior=receipt(d,key)
        check(reg["jobs"][key]==prior["job"] and study.collect(d,j)["metrics"]==prior["metrics"],
              "original statistics")
        subjects={}
        for work in j["after"]:
            rec=receipt(d,work)
            s=rec["job"]["seed"]
            n=rec["job"]["age"]
            r=rec["job"]["robot"]
            folder=d/"runs"/work
            z=read(folder/"evidence.json")
            source=receipt(root/"cross02",f"train-{r}-{s}-random")
            check(rec["job"]==reg["jobs"][work] and z["source"]["moment_count"]==n and
                  source["plan"]==study.PARENT and source["points"][str(n)]["identity"]==rec["parent"] and
                  source["points"][str(n)]["sha256"]==z["source"]["checkpoint"] and
                  source["inputs"]==z["source"]["inputs"],"original state")
            check(sum(a["steps"] for a in z["trajectories"])==64000 and len(z["outcomes"])==4,"rollout work")
            packed=compact(z)
            check(study.trial.analyse(expand(packed))==rec["estimate"],"lossless trial metrics")
            subjects[str(s)]=dict(**packed,receipt=sha(d/f"receipts/{work}.json"),raw=rec["evidence"],
                   weights=rec["weights"],parent=rec["parent"],seconds=rec["seconds"])
        all_rows[f'{j["robot"]}-{j["age"]}']=subjects
    return dict(batch=name,plan=reg["plan"],source=reg["source"],cases=all_rows,terminal=sha(d/"lanes-complete.json"),
                methods=list(study.trial.NAMES),fields=list(FIELDS),panels=list(study.PANELS),orders=["00","01","10","11"])


def combine(inputs):
    check(1<=len(inputs)<=2 and len({row["batch"] for row in inputs})==len(inputs),"one or two distinct blocks")
    result={}
    for robot in study.original.ROBOTS:
        for age in study.AGES:
            key=f"{robot}-{age}"
            groups=[]
            uniform=ties=0
            distinct=set()
            for data in inputs:
                name=data["batch"]
                b=study.BLOCKS[name][0]
                subjects=data["cases"][key]
                check(data["panels"]==list(study.PANELS) and data["fields"]==list(FIELDS) and
                      data["methods"]==list(study.trial.NAMES) and data["orders"]==["00","01","10","11"]
                      and sorted(map(int,subjects))==list(study.original.SEEDS[12*b:12*b+12])
                      and not distinct&subjects.keys(),"matched identities and order")
                distinct.update(subjects)
                entries=[]
                for s in sorted(subjects):
                    row=subjects[s]
                    z=study.trial.analyse(expand(row))
                    entries.append(z)
                    for choices in row["values"]:
                        scores=[q[0] for q in choices[:4]]
                        uniform+=int(len(set(scores))==1)
                        ties+=int(scores.count(max(scores))>1)
                groups.append(entries)
            all_stats=study.summarize(groups)
            check(math.isclose(all_stats["repeat/success/tied"]["estimate"],ties/(len(distinct)*4)),
                  "tie rate")
            result[key]=dict(identities=len(distinct),groups=len(groups),equal_success_four=uniform,
                             tied_first=ties,decisions=len(distinct)*4,metrics=all_stats)
    return dict(arms=result,formal_speedup=None,scope="One policy update after a fresh physical start. "
                "Original four-bin decisions only; extra dose arms outside the oracle comparison.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--batch",choices=tuple(study.BLOCKS),help="read completed batch on D54")
    args=p.parse_args()
    if args.batch:
        out=collect(args.root,args.batch)
    else:
        out=combine([read(args.root/(n+"-effects.json")) for n in study.BLOCKS])
    print(json.dumps(out,allow_nan=False,sort_keys=True))
