"""Retrospective sequence tests. No learning-curve endpoint appears among input features."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import statistics as ss
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools")]
from tools import rf_quality_report as qr,rf_quality_probe as probe
from tools.rf_quality_report import BASE,check,load,digest,save,tag,SEEDS,STEPS,DEV,TEST,ARMS,STARTS
from robofidelity.stages import REUSE,ORDER,PROFILE

MAIN=("current","falls","past","next")
INPUTS={
 "now":("current","falls"),
 "plan":MAIN,
 "mobility":MAIN+("m_tracking","resets"),
 "pre_value":MAIN+("p_value",),
 "pre_action":MAIN+("p_action",),
 "pre_boundary":MAIN+("p_sign","p_clip"),
 "pre_force":MAIN+("p_force","p_motion"),
 "lag_inverse_exploratory":MAIN+("lag_inv",),
 "radius_exploratory":MAIN+("inv_radius",),
 "combined_exploratory":MAIN+("combined_scale",),
 "td_ratio_exploratory":MAIN+("td_ratio",),
 "lag_adjusted_exploratory":MAIN+("lag_td","lag_value"),
 "pre_all":MAIN+("p_value","p_action","p_adv","p_clip","p_eligible"),
 "pre_all_exposure":MAIN+("x_value","x_action","x_adv","x_clip","x_eligible"),
 "measured_value":MAIN+("m_value",),
 "measured_action":MAIN+("m_action",),
 "measured_force":MAIN+("m_force","m_motion"),
 "measured_boundary":MAIN+("m_sign","m_clip","m_swap"),
 "measured_adv":MAIN+("m_adv","m_advantage_change"),
 "measured_kl":MAIN+("m_kl","m_command_rad"),
 "measured_d":MAIN+("m_relative2",),
 "measured_all":MAIN+("m_value","m_action","m_adv","m_clip","m_swap")
}


# Additional sensitivity check after inspecting the pre-specified comparison.
# Omit planned and historical budget features from both paths to isolate the added signal.
EXTRA=("pre_all","pre_boundary","pre_force","pre_value","measured_all","lag_inverse_exploratory")
for name in EXTRA:
    INPUTS["paired_"+name]=INPUTS["now"]+INPUTS[name][len(MAIN):]


def features(folder):
    panel=load(BASE/"probe.json")
    data=load(BASE/"impact.json")
    spec=load(BASE/"design.json")
    check(not panel["failed"] and not data["failed"] and len(data["records"])==len(panel["records"])==368
          and set(panel["records"])==set(data["records"]) and len(panel["mapping"])==448,"coverage")
    check(panel["source"]==digest(probe.__file__) and data["source"]==digest(ROOT/"tools/rf_quality_impact.py"),"source")
    entries={}
    from tools.rf_quality_radius import features as scales
    trial=scales()
    lag=load(BASE/"scale.json")["panels"]
    with qr.bundle(folder,"follow") as z:
        for name in ("impact.json","probe.json","models/quality.json"):
            check(qr.sha(z.read(name))==digest(BASE/name),"index")
        for group in probe.cases(spec):
            arm,s,u=group[0]
            name=tag(*group[0])
            receipt=z.read("receipts/"+name+".json")
            r=json.loads(receipt)
            check(qr.sha(receipt)==panel["records"][name] and r["parent_repeats"]==320 and not r["trial"]
                  and not r["warnings"] and r["probe_actions"]==2560 and r["checkpoint"]==spec["models"][name],
                  "paired state")
            if len(group)>1:
                alias=json.loads(z.read("checks/alias-"+name+".json"))
                check(alias["aliases"]==[v[0] for v in group[1:]] and alias["fingerprint"]==r["weights"],"reuse")
            raw=z.read("impact/"+name+".json")
            x=json.loads(raw)
            check(qr.sha(raw)==data["records"][name] and x["receipt"]==panel["records"][name] and
                  (x["arm"],x["seed"],x["update"])==group[0] and x["model"]==digest(BASE/"models/quality.json")
                  and [w["start"] for w in x["windows"]]==list(STARTS),"features")
            row=dict(**trial[name],resets=x["resets"],lag_inv=ss.mean(z["inv_sigma"] for z in lag[name]),
                     lag_td=ss.mean(z["normalized_td"] for z in lag[name]),
                     lag_value=ss.mean(z["normalized_value"] for z in lag[name]))
            for k,n in (("pre","p_"),("measured","m_")):
                for signal in x["windows"][0][k]:
                    row[n+signal]=ss.mean(v[k][signal] for v in x["windows"])
            for case in group:
                check(panel["mapping"][tag(*case)]==name and
                      spec["models"][tag(*case)]["actor"]==r["checkpoint"]["actor"],"prefix")
                entries[case]=row
    return entries


def exposure(method,lo,hi):
    counts=PROFILE.get(method,(8,8,8,8))
    return 1.-ss.mean(counts[t//128]/32 for t in range(lo,hi))


def outcomes(base):
    from tools import rf_stage_report as old
    official=load(base/"summary.json")
    with (base/"scores.csv").open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    check(len(rows)==896,"all endpoints required")
    y={}
    for r in rows:
        m=r["method"];u=int(r["update"]);s=int(r["seed"])
        check(m in ARMS and u in old.STEPS and s in SEEDS,"unexpected identity")
        check(int(r["passed"])==sum(int(r[k]) for k in old.PANELS),"endpoint")
        y[m,s,u]=(100*int(r["passed"])/960,100*int(r["fall"])/1152)
    check(len(y)==896 and all(abs(ss.mean(y[m,s,512][0] for s in SEEDS)-official["groups"][m]["success_pct"])<1.e-8
                              for m in ARMS),"curve duplicates")
    return y


def row_for(inputs,quality,arm,s,u,end):
    x=dict(inputs[arm,s,u])
    x["current"],x["falls"]=quality[arm,s,u]
    x["past"]=exposure(arm,0,u)
    x["next"]=exposure(arm,u,end)
    for k,v in list(x.items()):
        if k.startswith("p_"):x["x_"+k[2:]]=x["next"]*v
    return x


def predict(train,truth,test,columns):
    import numpy as np
    x=np.array([[r[k] for k in columns] for r in train],float)
    z=np.array([[r[k] for k in columns] for r in test],float)
    y=np.array(truth,float)
    mean=x.mean(0)
    sd=x.std(0)
    sd[sd<1.e-10]=1.
    a=np.clip((x-mean)/sd,-4.,4.)
    b=np.clip((z-mean)/sd,-4.,4.)
    w=np.linalg.solve(a.T@a+.25*len(a)*np.eye(len(columns)),a.T@(y-y.mean()))
    return np.clip(y.mean()+b@w,0.,100.).tolist()


def summarize(inputs,quality):
    import numpy as np
    train=[(arm,s) for arm in REUSE for s in DEV]
    test=[(arm,s) for arm in ORDER for s in TEST]
    check(len(train)==24 and len(test)==32 and not set(DEV)&set(TEST) and not set(REUSE)&set(ORDER),"split")
    results={}
    for u in STEPS:
        for end in sorted({u+64,512}):
            trainx=[row_for(inputs,quality,m,s,u,end) for m,s in train]
            testx=[row_for(inputs,quality,m,s,u,end) for m,s in test]
            metrics={}
            for idx,label in enumerate(("success","fall")):
                y=[quality[m,s,end][idx] for m,s in train]
                actual=[quality[m,s,end][idx] for m,s in test]
                predictions=dict(carry=[quality[m,s,u][idx] for m,s in test],constant=[ss.mean(y)]*len(test))
                predictions.update({k:predict(trainx,y,testx,v) for k,v in INPUTS.items()})
                errors={k:[abs(w-r) for w,r in zip(v,actual)] for k,v in predictions.items()}
                scores={}
                for k,err in errors.items():
                    d=[v-b for v,b in zip(err,errors["plan"])]
                    scores[k]=dict(mae=ss.mean(err),rmse=ss.mean(v*v for v in err)**.5,
                        wins=sum(v<0 for v in d),losses=sum(v>0 for v in d),median_error=ss.median(err),
                        seed_delta={str(s):ss.mean(x for x,(_,a) in zip(d,test) if a==s) for s in TEST},
                        method_delta={m:ss.mean(x for x,(a,_) in zip(d,test) if a==m) for m in ORDER},
                        omit_one={str(s):ss.mean(x for x,(_,a) in zip(d,test) if a!=s) for s in TEST})
                metrics[label]=dict(truth=actual,prediction=predictions,stats=scores)
            results[f"{u}-{end}"]=metrics
    return dict(schema="rf.quality.forecast.v1",sample_count=448,train=train,test=test,
                primary="384-512",primary_model="pre_all",baseline="plan",results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    parser.add_argument("--base",type=Path,default=ROOT/"data/stages")
    parser.add_argument("--write",action="store_true")
    a=parser.parse_args()
    report=summarize(features(a.folder),outcomes(a.base))
    path=BASE/"forecast.json"
    if a.write:save(path,report)
    else:check(qr.equal(json.loads(json.dumps(report)),load(path)),"forecast")
    for k,row in report["results"].items():
        print(k,{m:round(c["mae"],2) for m,c in row["success"]["stats"].items()
                 if m in ("carry","plan","pre_all","measured_all","measured_d")})
