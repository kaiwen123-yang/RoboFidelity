"""Separate exploratory perturbation and quota ablations, using cached CPU results."""
import argparse
import json
from pathlib import Path
import statistics as ss
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools.rf_quality_report import (BASE,TEST,check,digest,load,save,bundle,counts,tag,sha,
                                     check_profile,equal,STEPS,STARTS)
from tools.rf_quality_scale import corr
from robofidelity.stages import ORDER


def noise_test(z):
    index=load(BASE/"probe.json")
    raw=json.loads(z.read("stress.json"))
    check(raw["source"]==digest(ROOT/"tools/rf_quality_stress.py") and
          raw["input"]==digest(BASE/"scale.json")==sha(z.read("scale.json")),"stress labels")
    rows=[]
    for m in ORDER:
        for s in TEST:
            for u in STEPS:
                name=index["mapping"][tag(m,s,u)]
                r=raw["panels"][name]
                check([v["start"] for v in r]==list(STARTS[1:]),"lagged panels")
                rows.append((s,m,u,name,r))
    check(len(raw["panels"])==len({row[3] for row in rows}),"unique histories")
    result={}
    for method in ("td_only","fixed_noise","unit_ratio","lag_ratio"):
        output={}
        for measure in ("input_l2","kl","command_rad","relative2","absolute"):
            cells=[]
            for s,m,u,name,r in rows:
                value=ss.mean(v["input_l2"][method] if measure=="input_l2" else
                             ss.mean(o[method][measure] for o in v["orders"]) for v in r)
                cells.append((u,ss.mean(1/v["lag"] for v in r),value))
            output[measure]=dict(by_step={u:ss.median(y for k,_,y in cells if k==u) for u in STEPS},
                    rho=corr([x for _,x,_ in cells],[y for _,_,y in cells]),
                    per_step={u:corr([x for k,x,_ in cells if k==u],[y for k,_,y in cells if k==u]) for u in STEPS})
        result[method]=output
    return dict(checkpoint_rows=len(rows),unique=len(raw["panels"]),methods=result)


def additional(z,initial):
    data={"N":[],"L":[]}
    for p in (2,3):
        index=json.loads(z.read(f"feedback/panel{p}.json"))
        check(index["source"]==digest(ROOT/"tools/rf_quality_feedback.py") and len(index["records"])==12,"feedback")
        for name,h in index["records"].items():
            b=z.read("feedback/"+name+".json")
            r=json.loads(b)
            old=initial.read("rank/"+name+".json")
            control=json.loads(old)
            check(h==sha(b) and r["input"]==sha(old) and r["orders"]==control["orders"] and
                  control["seed"] in TEST and len(r["results"])==10,"paired settings")
            for x,y in zip(r["results"],control["results"],strict=True):
                check(x["axis"]==y["axis"] and x["start"]==y["start"],"matched order")
                n=counts(x["masks"]["feedback"])
                check_profile("reserve",n)
                check(n==counts(x["masks"]["quantity_random"]) and
                      counts(x["masks"]["conf4"])==[4]*32,"timing control")
                costs={k:ss.mean(order[0] for order in entries) for k,entries in x["orders"].items()}
                costs.update({k:ss.mean(order[0] for order in v["orders"]) for k,v in y["metrics"].items()})
                data[x["axis"]].append((control["seed"],costs,n,x["forced"]))
    out={}
    for k,v in data.items():
        check(len(v)==120,"all windows")
        pairs={}
        for a,b in (("reserve","conf4"),("feedback","conf4"),("feedback","reserve"),
                    ("feedback","quantity_random"),("feedback","event"),("reserve","matched")):
            diff=[z[a]-z[b] for s,z,n,f in v]
            pairs[a+"-"+b]=dict(won=sum(d<0 for d in diff),lost=sum(d>0 for d in diff),
                    by_seed={str(s):ss.mean(d for d,r in zip(diff,v) if r[0]==s) for s in TEST})
        out[k]=dict(count=len(v),costs={m:ss.mean(y[m] for s,y,n,f in v) for m in v[0][1]},
                    no_fine=sum(n.count(0) for _,_,n,_ in v),forced=sum(f for _,_,n,f in v),pairs=pairs)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--write",action="store_true")
    a=p.parse_args()
    with bundle(a.folder,"extra") as z,bundle(a.folder,"measures") as orig:
        report=dict(stress=noise_test(z),allocation=additional(z,orig))
    dst=BASE/"exploratory.json"
    if a.write:save(dst,report)
    else:check(equal(json.loads(json.dumps(report)),load(dst)),"replication")
    print("verified",report["stress"]["unique"],"distinct probe policies")
