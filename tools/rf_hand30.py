"""LEAP Hand. Keep 128 requests, fork after 16 updates on a new random stream."""
from pathlib import Path
from unittest.mock import patch

from tools import rf_turnalarm29 as h
from tools.rf_pool import read,write,check,sha
from robofidelity import guard30 as policy

ROOT=Path(__file__).resolve().parents[1]
PRIOR=read(ROOT/"data/review29/turnalarm29.json")["plan"]
BASE=h.TRAIN
ARMS=BASE+("coin","stuck","fade","safe","reverse")
PHASE="holdout30"
PANELS=(3012311,3012312)
study=h.study


def design():
    p={"source":study.node("hand","source",hold=["../turnalarm29/lanes-complete.json#plan","==",PRIOR])}
    for age in h.AGES:
        key=f"fit-{age}"
        p[key]=study.node("hand","fit",age=age,needs=["source"])
        pairs=[]
        for i,s in enumerate(study.HAND):
            state=f"warm-{age}-{s}"
            p[state]=study.node("hand","state",age=age,seed=s,windows=2,phase=PHASE+"-warm",needs=[key])
            for f,o in h.DRAWS:
                arms=ARMS if (i+f)%2==0 else ARMS[::-1]
                pairs.append(study.group(p,"hand",state,PHASE,f,o,arms,32,(16,32)))
        p[f"eval-{age}"]=study.node("hand","eval",age=age,after=pairs)
    p["report"]=study.node("hand","summary",after=list(p))
    return p


def jobs(root):
    d=root.parent/"turnalarm29"
    check(sha(d/"plan.json")==PRIOR,"previous hand study")
    for f in ("tools/rf_turnalarm29.py","tools/rf_finger29.py","tools/rf_seat_native28.py","tools/rf_seat28.py"):
        check(sha(d/"repo"/f)==sha(ROOT/f),"hand protocols")
    return study.inputs(root,design())


def examples(pairs):
    rows=[]
    for (seed,f,o),v in pairs.items():
        x=v["results"]["random"]
        a,b=([w/64 for w in x[u][:2]] for u in ("16","32"))
        rows.append(dict(seed=seed,u=16,x=v["features"],y=policy.targets(a,b)))
    return rows


def fit(d,folder,age):
    end=read(d/"lanes-complete.json")
    check(sha(d/"plan.json")==end["plan"]==PRIOR,"calibration source")
    pairs={}
    for s in study.HAND:
        for f,o in h.DRAWS:
            key=f"pair-learn-hand-{age}-{s}-{f}-{o}"
            if end["states"][key]!="done":
                return dict(eligible=False,missing=key)
            r=study.receipt(d,key)
            j=r["job"]
            check((j["seed"],j["age"],j["phase"],j["future"],j["order"])==(s,age,"learn",f,o),"input")
            pairs[s,f,o]=r
    models=h.fit(pairs)
    models["warning"]=policy.train(examples(pairs),study.HAND)
    write(folder/"models.json",models)
    return dict(eligible=True,models=sha(folder/"models.json"),parents=len(study.HAND),source_plan=PRIOR)


def decide(j,x,models):
    k,s=j["arm"],j["seed"]
    check(k in ARMS and j["phase"]==PHASE,"validation")
    warn=policy.warn(models["warning"],s,16,x)
    def pred(a):
        return h.risk.predict(h.risk.selected(models[a],s)["model"],x)
    changes={a:pred(a) for a in ("slow","fast")}
    safe={a:y[0] for a,y in changes.items() if y[0]>0 and y[1]<=0}
    best=max(safe,key=safe.get) if safe else "random"
    if k in BASE:
        action=k
    else:
        alarm=warn["lost"] or warn["fade"]
        coin=h.risk.draw_index(s,"holdout30"+str(j["age"])+str(j["future"]),3)==0
        action={"coin":"slow" if coin else "random",
                "stuck":"slow" if warn["lost"] else "random",
                "fade":"slow" if warn["fade"] else "random",
                "safe":best if alarm else "random",
                "reverse":"fast" if alarm else "random"}[k]
    return dict(action=action,warning=warn,prediction=pred("risk"),changes=changes)


def evaluate(root,job):
    age=job["age"]
    pairs={}
    for key in job["after"]:
        q=study.receipt(root,key)
        j=q["job"]
        pairs[j["seed"],j["future"],j["order"]]=q
    models=h.models_for(root,dict(age=age,phase=PHASE))
    with patch.object(h,"TEST",ARMS):
        out=h.evaluate(pairs)
    out["legacy_risk"]=out.pop("events_by_draw")
    out["warnings"]=policy.metrics(examples(pairs),models["warning"])
    # Count false interventions and harmful consequences separately for each random suffix.
    audit={}
    for k in ARMS[3:]:
        records=[]
        for (s,f,o),p in pairs.items():
            z=p["decisions"][k]
            if z["action"]=="random":
                continue
            base=p["results"]["random"]
            now=base["16"][0]/64
            end=base["32"]
            factual=p["results"][k]["32"]
            lost,fade=policy.targets((now,base["16"][1]/64),(end[0]/64,end[1]/64))[:2]
            records.append(dict(seed=s,draw=f,order=o,action=z["action"],lost=lost,fade=fade,
                                success=factual[0]-end[0],drop=factual[1]-end[1]))
        audit[k]=dict(acted=len(records),drop_increased=sum(q["drop"]>0 for q in records),
                      false_alarms=sum(not(q["lost"] or q["fade"]) for q in records),records=records)
    out["interventions"]=audit
    return out


def measure(root,folder,job):
    k=job["kind"]
    if k=="fit":
        return fit(root.parent/"turnalarm29",folder,job["age"])
    if k=="source":
        d=root.parent/"turnalarm29"
        check(sha(d/"plan.json")==read(d/"lanes-complete.json")["plan"]==PRIOR,"CPU release")
        return h.measure(root,folder,job)
    if k in ("branch","pair"):
        with patch.object(h,"PANELS",{PHASE:PANELS}),patch.object(h,"TEST",ARMS),patch.object(h,"decide",decide):
            return h.branch(root,folder,job) if k=="branch" else h.pair(root,job)
    if k=="eval":
        missing=[n for n in job["after"] if read(root/f"state/{n}.json")["state"]!="done"]
        if missing:
            return dict(eligible=False,missing=missing)
        out=dict(eligible=True,scores=evaluate(root,job),formal_speedup=None)
        write(folder/"comparison.json",out)
        return out
    check(k in ("state","summary"),"hand stage")
    return h.measure(root,folder,job)
