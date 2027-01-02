"""Native G1 only. Cross the original feedforward term at training and at evaluation without tuning it."""
from __future__ import annotations

from pathlib import Path
import os
import time
from unittest.mock import patch

from tools import rf_cross02 as first,rf_fork02 as trial,rf_review27 as stats
from tools.rf_pool import read,sha,write,check
from tools.rf_drift29 import receipt
from tools.rf_reconcile26 import signature

ROOT=Path(__file__).resolve().parents[1]
BLOCKS={"support02":(0,"fork02"),"supportb02":(1,"forkb02")}
ARMS=("fixed1","fixed2","random","physical","signed")
PANELS={"original":first.SCENES,"fresh":(2740351,2740352,2740353,2740354)}
CELLS=("on_on","on_off","off_on","off_off")
PRIMARY="fixed1"
PARENT=trial.PARENT


def design(number,upstream,digest):
    def job(k,**kw):
        return dict(cpu=True,python="py42",kind=k,block=number,source=PARENT,**kw)
    tasks={"control":job("control",hold=[f"../{upstream}/lanes-complete.json#plan","==",digest])}
    keys=[]
    for i,s in enumerate(first.SEEDS[number*12:(number+1)*12]):
        arms=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
        for a in (arms if number==0 else arms[::-1]):
            tasks[f"fit-{s}-{a}"]=job("g1",seed=s,arm=a,robot="g1",updates=512,points=list(first.POINTS),
                    panels={k:list(v) for k,v in PANELS.items()},needs=["control"])
        key=f"pair-{s}"
        keys.append(key)
        tasks[key]=job("pair",seed=s,needs=[f"fit-{s}-{a}" for a in ARMS])
    tasks["report"]=job("report",after=list(tasks),pairs=keys)
    return tasks


def jobs(root):
    number,batch=BLOCKS[root.name]
    parent=root.parent/"cross02"
    check(sha(parent/"plan.json")==PARENT==read(parent/"lanes-complete.json")["plan"] and
          set(read(parent/"lanes-complete.json")["states"].values())=={"done"},"complete source")
    for k in ("robofidelity/cross22.py","robofidelity/trigger27.py","robofidelity/credit02.py",
              "robofidelity/platform26.py","tools/rf_cross02.py","tools/rf_trigger27.py","tools/rf_transfer27.py"):
        check(sha(ROOT/k)==sha(parent/"repo"/k),"unmodified source")
    d=root.parent/batch
    fp=sha(d/"plan.json")
    check(fp==read(d/"registration.json")["plan"],"upstream registration")
    return design(number,batch,fp)


def compact(z,panels):
    check(tuple(q["result"]["scenario"] for q in z)==tuple(panels) and len(z)==4,"scenario list")
    masks=[]
    bins=[[0]*3 for _ in range(3)]
    bad=[]
    correct=0
    accidents=0
    for i in (0,2):
        stats0,bits=first.old.prior.collapse("g1",z[i:i+2])
        masks+=bits
        correct+=stats0["success"]
        accidents+=stats0["unsafe"]
        for j,group in enumerate(stats0["bins"]):
            bins[j]=[x+y for x,y in zip(bins[j],group,strict=True)]
        bad.extend(int(v>=0) for q in z[i:i+2] for v in q["failed_at"])
    check(sum(bad)==accidents and sum(masks)==correct and len(bad)==len(masks)==192,"original scores")
    return dict(success=correct,unsafe=accidents,bands=bins,signature=signature([q["strength"] for q in z]),
                success_bits=f"{sum(v<<i for i,v in enumerate(masks)):048x}",
                unsafe_bits=f"{sum(v<<i for i,v in enumerate(bad)):048x}")


def control(lib,root,folder,laws):
    """Check the static controls and replay both six-step training forks without claiming a trial."""
    prior=root.parent/"cross02"
    ref=receipt(prior,"control-g1")
    check(ref["plan"]==PARENT,"control source")
    controls={}
    evidence={}
    for p,scenes in PANELS.items():
        controls[p]={}
        evidence[p]={}
        for mode,name in (("on","zero"),("off","ankle")):
            z=first.old.panel(lib,"g1",None,laws[mode],scenes)
            if p=="original":
                check(z==ref["results"][name],"unchanged static control")
            evidence[p][mode]=z
            controls[p][mode]=compact(z,scenes)
        check(controls[p]["off"]["signature"]==controls[p]["on"]["signature"],"controller input")
    write(folder/"controls.json",evidence)
    s=first.SEEDS[0]-1
    tests={}
    for k,which in (("on","on"),("first","off"),("repeat","off")):
        with patch.object(lib,"Task",laws[which]):
            actual=first.run(lib,folder/k,"g1",s,"signed",6)
        tests[k]=dict(policy=actual["points"]["6"]["identity"],requests=actual["requests"],
                      initial=actual["initial"],progress=actual["progress"],rng=actual["points"]["6"]["rng"])
    pilot=receipt(prior,"check-g1")
    check(tests["first"]==tests["repeat"] and tests["on"]["requests"]==pilot["requests"]
          and tests["first"]["rng"]==tests["on"]["rng"] and tests["first"]["initial"]==tests["on"]["initial"]
          and tests["first"]["policy"]!=tests["on"]["policy"],"paired training guard")
    z=lib.t.load(prior/"runs/check-g1/first/u6.pt",map_location="cpu",weights_only=True)
    check(lib.digest(z)==tests["on"]["policy"],"prior pilot replay")
    return dict(eligible=True,repeats=tests,controls=controls,raw=sha(folder/"controls.json"))


def fit(lib,root,folder,j,laws):
    s,arm=j["seed"],j["arm"]
    check(arm in ARMS and j["robot"]=="g1" and j["updates"]==512 and
          j["panels"]=={k:list(z) for k,z in PANELS.items()},"prespecified contrast")
    prior=root.parent/"cross02"
    name=f"train-g1-{s}-{arm}"
    source=receipt(prior,name)
    check(source["plan"]==PARENT and source["job"]["arm"]==arm and source["job"]["seed"]==s,"paired source")
    old=first.old.prior.load(lib,prior/f"runs/{name}/u512.pt",source["points"]["512"])
    with patch.object(lib,"Task",laws["off"]):
        r=first.run(lib,folder,"g1",s,arm,512)
    check(r["initial"]==source["initial"] and
          all(v["rng"]==source["points"][u]["rng"] for u,v in r["points"].items()) and
          all(r["work"][k]==source["work"][k] for k in ("steps","actions","fine")),"same learning inputs")
    if arm=="random":
        check(r["requests"]==source["requests"],"random assignments changed")
    new=first.old.prior.load(lib,folder/"u512.pt",r["points"]["512"])
    actors={k:first.old.actor(lib,"g1",s,z) for k,z in (("on",old),("off",new))}
    baseline=receipt(root,"control")["controls"]
    evidence={}
    cells={}
    costs={}
    for panel,choices in PANELS.items():
        evidence[panel]={}
        cells[panel]={}
        costs[panel]={}
        for key in CELLS:
            train,test=key.split("_")
            previous=(panel,key)==("original","on_on")
            if previous:
                z=source["terminal"]
                clock=None
            else:
                start=time.perf_counter()
                z=first.old.panel(lib,"g1",actors[train],laws[test],choices)
                clock=time.perf_counter()-start
            row=compact(z,choices)
            check(row["signature"]==baseline[panel][test]["signature"],"changed disturbance")
            evidence[panel][key]=z
            cells[panel][key]=row
            costs[panel][key]=clock
    write(folder/"evaluation.json",evidence)
    audit={k:r[k] for k in ("initial","points","progress","work","train_s","credit_s")}
    if "requests" in r:
        audit.update(inputs=r["inputs"],requests=r["requests"])
    return dict(eligible=True,prior=sha(prior/f"receipts/{name}.json"),evaluation=sha(folder/"evaluation.json"),
                prepared=audit,prior_train_s=source["train_s"],scores=cells,judge_s=costs,formal_speedup=None)


def contrasts(cells,basics):
    """All contrasts use paired episode counts. The comparison to the exact controller is essential."""
    result={}
    for field in ("success","unsafe"):
        z={k:row[field] for k,row in cells.items()}
        on=basics["on"][field]
        off=basics["off"][field]
        # off means no static feedforward torque. Residual feedback and kicking force stay fixed.
        result[field]=dict(original_learning=z["on_on"]-on,modified_learning=z["off_off"]-off,
            static_bias=off-on,matched_system=z["off_off"]-z["on_on"],
            learning_change=(z["off_off"]-off)-(z["on_on"]-on),
            testing_if_trained_on=z["on_off"]-z["on_on"],
            testing_if_trained_off=z["off_off"]-z["off_on"],
            training_if_test_on=z["off_on"]-z["on_on"],
            training_if_test_off=z["off_off"]-z["on_off"],
            interaction=z["off_off"]-z["off_on"]-z["on_off"]+z["on_on"])
    return result


def pair(root,j):
    static=receipt(root,"control")
    check(sha(root/"runs/control/controls.json")==static["raw"],"static controls changed")
    cases={}
    signatures=set()
    for k in j["needs"]:
        v=receipt(root,k)
        z=v["prepared"]
        a=v["job"]["arm"]
        check(v["job"]["seed"]==j["seed"] and a in ARMS,"identity")
        work=root/"runs"/k
        f=work/"evaluation.json"
        check(sha(f)==v["evaluation"] and sha(work/"progress.json")==z["progress"] and
              all(sha(work/f"u{u}.pt")==q["sha256"] for u,q in z["points"].items()),"current evidence")
        if "requests" in z:
            check(sha(work/"requests.bin")==z["requests"] and sha(work/"inputs.npz")==z["inputs"],"actual schedule")
        scores=read(f)
        check(v["scores"]=={p:{c:compact(scores[p][c],panels) for c in CELLS}
                              for p,panels in PANELS.items()},"native score")
        signatures.add((z["initial"],tuple(z["points"][str(u)]["rng"] for u in first.POINTS)))
        metrics={p:contrasts(v["scores"][p],static["controls"][p]) for p in PANELS}
        cases[a]=dict(training_s=z["train_s"],prior_s=v["prior_train_s"],scores=v["scores"],metrics=metrics)
    check(len(signatures)==1 and set(cases)==set(ARMS),"balanced")
    return dict(eligible=True,measurements=cases,formal_speedup=None)


def summary(groups):
    check(len(groups) in (1,2) and all(len(g)==12 for g in groups),"development identities")
    empty=[[0.]*len(g) for g in groups]
    def sample(fn):
        return stats.summary(empty,[[100.*fn(row)/192. for row in g] for g in groups])
    study={}
    for p in PANELS:
        out={}
        for a in ARMS:
            values={}
            for field in ("success","unsafe"):
                trial=groups[0][0][a]["metrics"][p][field]
                values[field]={k:sample(lambda row:row[a]["metrics"][p][field][k]) for k in trial}
            out[a]=values
        for a,b in (("signed","random"),("physical","random"),("signed","physical"),("signed","fixed1")):
            for c in ("on_on","off_off"):
                out[a+"-vs-"+b+"-"+c]={f:sample(lambda row:row[a]["scores"][p][c][f]-row[b]["scores"][p][c][f])
                                       for f in ("success","unsafe")}
        study[p]=out
    return study


def measure(root,folder,j):
    k=j["kind"]
    if k=="pair":
        return pair(root,j)
    if k=="report":
        states={a:read(root/f"state/{a}.json")["state"] for a in j["after"]}
        missing={a:v for a,v in states.items() if v!="done"}
        if missing:
            r=dict(eligible=False,missing=missing,formal_speedup=None)
        else:
            data=[receipt(root,a)["measurements"] for a in j["pairs"]]
            r=dict(eligible=True,values=summary([data]),basic=receipt(root,"control")["controls"],
                   formal_speedup=None,primary=PRIMARY,independent_identities=len(data))
        write(folder/"comparison.json",r)
        return r
    from robofidelity import cross22 as lib,platform26
    lib.t.set_num_threads(1)
    if os.nice(0)<15:
        os.nice(15-os.nice(0))
    laws={k:platform26.residual(ff=k=="on") for k in ("on","off")}
    if k=="control":
        return control(lib,root,folder,laws)
    check(k=="g1","native G1 only")
    return fit(lib,root,folder,j,laws)
