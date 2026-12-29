"""Turn alarms and signed, supported finger exchanges. No evaluation read in a live decision."""
from pathlib import Path
from unittest.mock import patch
import math
from tools import rf_finger29 as finger
from tools.rf_pool import check,read,sha,write
from robofidelity import alert29 as risk

ROOT=Path(__file__).resolve().parents[1]
PRIOR=read(ROOT/"data/review29/finger29.json")["plan"]
study=finger.study
sim=finger.sim
AGES=finger.AGES
DRAWS=finger.DRAWS
TRAIN=("random","slow","fast")
TEST=TRAIN+("warn","opposite","coin","gain")
PANELS={"learn":(2907281,2907282),"trial":(2907291,2907292)}


def design():
    p={"source":study.node("hand","source",hold=["../finger29/lanes-complete.json#plan","==",PRIOR])}
    for age in AGES:
        for phase,arms in (("learn",TRAIN),("trial",TEST)):
            keys=[]
            dependency="source" if phase=="learn" else "fit-"+str(age)
            for i,s in enumerate(study.HAND):
                state=f"{phase}-state-{age}-{s}"
                p[state]=study.node("hand","state",age=age,seed=s,windows=2,phase=phase+"-warm",needs=[dependency])
                for f,o in DRAWS:
                    order=arms if (i+f)%2==0 else arms[::-1]
                    keys.append(study.group(p,"hand",state,phase,f,o,order,32,(16,32)))
            if phase=="learn":
                p[f"fit-{age}"]=study.node("hand","fit",age=age,needs=keys)
            else:
                p[f"eval-{age}"]=study.node("hand","eval",age=age,after=keys)
    p["report"]=study.node("hand","summary",after=list(p))
    return p


def jobs(root):
    check(sha(root.parent/"finger29/plan.json")==PRIOR,"original hand batch")
    return study.inputs(root,design())


def features(x):
    import numpy as np
    x=np.asarray(x)
    check(x.shape==(16,1024,3) and np.isfinite(x).all(),"past 16 windows")
    supported,omega,motion=x.transpose(2,0,1)
    check(np.isin(supported,[0.,1.]).all(),"support")
    vel=np.tanh(omega)
    return risk.features(np.stack([supported.mean(1),(supported*vel).mean(1),
        (supported*(omega<=0)).mean(1),(supported*np.abs(vel)).mean(1),motion.mean(1)],1))


def fit(pairs):
    import numpy as np
    ids=study.HAND
    check(set(pairs)=={(s,f,o) for s in ids for f,o in DRAWS},"complete training identities")
    x,y,delta={},{},{a:{} for a in TRAIN[1:]}
    for s in ids:
        rr=[pairs[s,f,o] for f,o in DRAWS]
        x[s]=np.mean([p["features"] for p in rr],0).tolist()
        def scores(a,u):
            return np.mean([p["results"][a][u][:2] for p in rr],0)/64
        base=scores("random","32")
        y[s]=risk.outcomes(scores("random","16")[0],base)
        for a,z in delta.items():
            z[s]=(scores(a,"32")-base).tolist()
    return dict(risk=risk.train_models(ids,x,y),
                **{k:risk.fit_block(ids,x,v) for k,v in delta.items()})


def decide(j,x,models):
    k=j["arm"]
    if j["phase"]=="learn":
        check(k in TRAIN,"calibration arm")
        return dict(action=k)
    check(k in TEST,"validation arm")
    s=j["seed"]
    m=risk.selected(models["risk"],s)
    pred=risk.predict(m["model"],x)
    score=risk.priority(pred)
    changes={a:risk.predict(risk.selected(models[a],s)["model"],x) for a in ("slow","fast")}
    good={a:z[0] for a,z in changes.items() if z[0]>0 and z[1]<=0}
    if k=="gain":
        action=max(good,key=good.get) if good else "random"
    elif k in TRAIN:
        action=k
    else:
        fired={"warn":score>=m["priority"][1],"opposite":score<=m["priority"][0],
               "coin":risk.draw_index(s,"hand"+str(j["age"])+str(j["future"]),3)==0}[k]
        action="slow" if fired else "random"
    return dict(action=action,prediction=pred,score=score,limits=m["priority"],changes=changes)


def models_for(root,j):
    if j["phase"]=="learn":
        return None
    k="fit-"+str(j["age"])
    r=study.receipt(root,k)
    f=root/"runs"/k/"models.json"
    check(r["models"]==sha(f),"frozen hand model")
    return read(f)


original=finger.request


def mask(x,action,seed):
    how={"random":"random","slow":"slow16","fast":"fast16"}[action]
    return original(x,how,seed)


def branch(root,folder,j):
    models=models_for(root,j)
    history=[]
    decision={}
    def select(values,arm,seed):
        u=len(history)
        check(arm==j["arm"] and u<32 and seed==sim.stream(j,"roster",u),"hand clock")
        if u==16:
            decision.update(decide(j,features(history),models))
        history.append(values.copy())
        return mask(values,decision.get("action","random"),seed)
    with patch.object(finger,"request",select),patch.object(finger,"PANELS",PANELS[j["phase"]]):
        r=finger.branch(root,folder,j)
    check(len(history)==32 and "action" in decision,"decision")
    return dict(**r,decision=decision)


def pair(root,j):
    import numpy as np
    results={}
    common=set()
    decisions={}
    signatures={}
    models=models_for(root,j)
    panels=list(PANELS[j["phase"]])
    for k in j["needs"]:
        r=study.receipt(root,k)
        spec=r["job"]
        arm=spec["arm"]
        check(all(spec[f]==j[f] for f in ("robot","phase","age","seed","future","order")),"identity")
        folder=root/"runs"/k
        check(all(sha(folder/file)==v for file,v in r["evidence"].items()),"raw logs")
        rows=read(folder/"trace.json")
        with np.load(folder/"signals.npz",allow_pickle=False) as f:
            x=f["values"]
        check(len(rows)==len(x)==r["updates"]==32 and r["substeps"]==32*study.rule.steps("hand"),"work")
        z=features(x[:16])
        how=decide(spec,z,models)
        check(how==r["decision"],"decision replay")
        decisions[arm]=how
        signatures[arm]=(sim.stamp(x),tuple((v["actor"],v["request"]) for v in rows))
        raw=bytearray()
        for u,v in enumerate(rows):
            a=how["action"] if u>=16 else "random"
            seed=sim.stream(spec,"roster",u)
            m=mask(x[u],a,seed)
            check(sim.stamp(m)==v["request"] and
                int((m[0]!=mask(x[u],"random",seed)[0]).sum())==(32 if a!="random" else 0),"replay swap")
            raw.extend(study.rule.validate(m,1024))
        check(raw==(folder/"requests.bin").read_bytes(),"every action")
        common.add((r["parent"],r["learner"],sim.stamp(x[:16]),
                    tuple((v["noise"],v["order"]) for v in rows),
                    tuple((v["actor"],v["request"]) for v in rows[:16])))
        results[arm]={}
        check(set(r["points"])=={"16","32"},"points")
        for u,v in r["points"].items():
            q=v["score"]
            p=q["detail"]["raw"]
            check(sha(folder/f"actor-{u}.pt")==v["sha256"] and q["actor"]==rows[int(u)-1]["actor"],"weight")
            check(panels==q["detail"]["panels"] and sim.hand_detail(panels,p)==q["detail"],"cases")
            values=[sum(t[w] for t in p) for w in ("success","drop","limit")]
            check(values==q["values"],"verdict")
            only=sum(y<math.pi and h>=10 and c>=2 and not drop and not bound
                for t in p for y,h,c,drop,bound in zip(*(t["per_case"][k] for k in
                    ("support_yaw","hold","tip_changes","drop","limited")),strict=True))
            results[arm][u]=values+[only]
    arms=TRAIN if j["phase"]=="learn" else TEST
    check(len(common)==1 and set(arms)==set(results) and
          len({tuple(v["16"]) for v in results.values()})==1,"exact common prefix")
    for k in arms:
        match=decisions[k]["action"]
        check(signatures[k]==signatures[match] and results[k]==results[match],
              "dynamic arm must match chosen trajectory and scores")
    return dict(eligible=True,results=results,decisions=decisions,features=z)


def evaluate(pairs):
    check(set(pairs)=={(s,f,o)for s in study.HAND for f,o in DRAWS},"paired trial")
    def rates(arm,i):
        return [[sum(pairs[s,f,o]["results"][arm]["32"][i]for f,o in DRAWS)*100/128
                 for s in group]for group in sim.grip.BLOCKS.values()]
    result={}
    for arm in TEST:
        result[arm]={field:finger.review.summary(rates("random",i),rates(arm,i))
                     for i,field in enumerate(("success","drop","limit","angle_only"))}
        result[arm]["count"]={a:sum(p["decisions"][arm]["action"]==a for p in pairs.values()) for a in TRAIN}
    y=[risk.outcomes(p["results"]["random"]["16"][0]/64,
         [v/64 for v in p["results"]["random"]["32"][:2]])for p in pairs.values()]
    p=[v["decisions"]["random"]["prediction"]for v in pairs.values()]
    return dict(results=result,events_by_draw={k:risk.scorecard([r[i]for r in y],[r[i]for r in p])
                                               for i,k in enumerate(("failure","decline"))})


def measure(root,folder,job):
    k=job["kind"]
    if k=="source":
        d=root.parent/"finger29"
        check(sha(d/"plan.json")==read(d/"lanes-complete.json")["plan"]==PRIOR,"CPU release")
        return finger.measure(root,folder,job)
    if k=="state":
        return study.state(root,folder,job)
    if k=="branch":
        return branch(root,folder,job)
    if k=="pair":
        return pair(root,job)
    needs=job.get("needs",job.get("after"))
    missing={s:read(root/f"state/{s}.json")["state"] for s in needs if read(root/f"state/{s}.json")["state"]!="done"}
    if missing:
        return dict(eligible=False,missing=missing,formal_speedup=None)
    if k=="summary":
        z={str(a):study.receipt(root,f"eval-{a}")["scores"] for a in AGES}
        r=dict(eligible=True,scores=z,formal_speedup=None)
    else:
        pairs={}
        for key in needs:
            q=study.receipt(root,key)
            spec=q["job"]
            pairs[spec["seed"],spec["future"],spec["order"]]=q
        if k=="fit":
            write(folder/"models.json",fit(pairs))
            return dict(eligible=True,models=sha(folder/"models.json"))
        check(k=="eval","stage")
        r=dict(eligible=True,scores=evaluate(pairs),formal_speedup=None)
    write(folder/"comparison.json",r)
    return r
