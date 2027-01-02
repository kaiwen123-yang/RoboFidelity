"""Sensitivity of quality *differences* to identities, never a requalification of a failed run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_review27 as stats
from tools.rf_drift29 import receipt
from tools.rf_pool import check,sha,read
from tools.rf_reconcile26 import score
from tools.rf_wide_eval import reduce

BASE="anchor27/B1"
STRONG="replay29/rowcone"
SEEDS=[str(s) for s in range(2319025,2319049)]


def collect(root):
    arms=read(ROOT/"data/review02/observed.json")["all_40"]
    old=read(ROOT/"data/review28/v24.json")["cases"]["B1"]
    values={}
    for name in [BASE,STRONG,*sorted(arms)]:
        batch,mode=name.split("/")
        d=root/batch
        key=mode+"-report"
        reg=read(ROOT/f"data/review{batch[-2:]}/{batch}.json")
        end=read(d/"lanes-complete.json")
        check(end["plan"]==reg["plan"]==sha(d/"plan.json") and end["states"][key]=="done","bound report")
        y=receipt(d,key)
        r=receipt(d,mode+"-u512")
        raw=d/f"runs/{mode}-u512"/("group0-rows.json" if name==BASE else "scores-rows.json")
        if name==BASE:
            check(len(r["recorded"])==1 and r["matches"]==72,"full baseline panel")
            expected=r["recorded"][0]["raw"]
        else:
            expected=r["raw"]
        check(sha(raw)==expected and reduce(read(raw))==r["rows"] and
              {str(q["seed"]):q for q in r["rows"]}==y["final"],"panel binding")
        check(sorted(y["final"])==SEEDS and y["n"]==len(y["confirmations"]),"all policies")
        table={}
        for s in SEEDS:
            p=y["final"][s]
            check(p["joint_limit"]==p["nonfinite"]==0,"safety")
            table[s]=[p["strict"],p["fall"],int(s in y["confirmations"]),int(score(p) and s in y["confirmations"])]
        totals=list(map(sum,zip(*table.values(),strict=True)))
        if name==BASE:
            check(all(old["by_id"][s]==table[s][:2] for s in SEEDS) and totals==[18238,3019,6,5],"fixed V3")
        elif name==STRONG:
            check(totals==[19432,1884,12,10] and receipt(d,"check-rowcone")["different"]==0,"strong control")
        else:
            check(totals==[arms[name][k] for k in ("strict","falls","confirmed","retained")],"old audit totals")
        values[name]=dict(actors=table,report=sha(d/f"receipts/{key}.json"),raw=expected,plan=end["plan"])
    return values


def details(rows):
    import numpy as np
    check(BASE in rows and STRONG in rows and len(rows)==42,"complete old cohort")
    out={}
    base=np.array([rows[BASE]["actors"][s] for s in SEEDS],dtype=int)
    for name,value in rows.items():
        if name==BASE:
            continue
        x=np.array([value["actors"][s] for s in SEEDS],dtype=int)
        delta=x-base
        vals={}
        for i,(k,den) in enumerate((("strict",960),("fall",1152),("confirmed",1),("retained",1))):
            total=int(delta[:,i].sum())
            single=100*(total-delta[:,i])/(den*23)
            vals[k]=dict(total=total,positive=int((delta[:,i]>0).sum()),negative=int((delta[:,i]<0).sum()),
                  zero=int((delta[:,i]==0).sum()),leave_one_min_pp=float(single.min()),
                  leave_one_max_pp=float(single.max()),paired=stats.summary([100*base[:,i]/den],[100*x[:,i]/den]))
        out[name]=vals
    return dict(results=out,paired_identities=24,formal_speedup=None,
           scope="Descriptive per-metric intervals on the same 24 starts. Do not select, exclude or validate methods on these results.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--from-evidence",action="store_true")
    a=p.parse_args()
    rows=read(a.root)["source"] if a.from_evidence else collect(a.root)
    print(json.dumps(dict(source=rows,summary=details(rows)),sort_keys=True,allow_nan=False))
