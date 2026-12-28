"""Matched interventions in one rollout, then independent closed-loop learning. CPU only."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import os
import time
import math

from robofidelity import seat28 as rule
from tools import rf_seat_native28 as sim, rf_review27 as review
from tools.rf_pool import check,read,sha,write

GO=tuple(sim.c.h.TEST)
HAND=tuple(s for group in sim.grip.BLOCKS.values() for s in group)
SEEDS={"go":GO,"hand":HAND}
AGES={"go":(448,256),"hand":(384,448)}
PY={"go":"py40","hand":"py42"}
MAINS={"seatgo28":"go","seathand28":"hand"}
PILOT="seatpilot28"
HAND_CHECK="seatcheck28"
HAND_RETRY="seatspin28"
PILOTS={PILOT:(("hand",HAND[0],128),("go",2319017,256)),HAND_CHECK:(("hand",HAND[0],128),)}
ORIGINAL="cf876b7dc6da1f1881c0b51deb0fd8d85ce9cacbd857f8e3c31f72e0a10e0c1a"
RECOUNT="seatpair28"
REPLAY={"hand":(HAND_CHECK,"6ced98276a2b3de88292762f56d88bbcf0dd593c7554ea222f7008e8265b3e51"),
        "go":(PILOT,ORIGINAL)}
ACTIVE={"seatdog28":"go","seatleap28":"hand"}
CAUSE="12d9416ed0f24f8b7c990c4d8348fbcc0b292b77525f6a03f0c4597fa22f97d6"
ROLES=("base","one","sixteen","other","copy")
DRAWS=((0,0),(0,1),(1,0),(1,1))


def pilot_for(name):
    if name in ACTIVE:
        return RECOUNT
    return HAND_CHECK if name==HAND_RETRY else PILOT


def fold(robot,seed):
    # Both pre-existing LEAP blocks contribute two distinct parents to each evaluation fold.
    return SEEDS[robot].index(seed)%3


def node(robot,kind,**attrs):
    return dict(robot=robot,kind=kind,cpu=True,python=PY[robot],**attrs)


def prepare(plan,robot,s,age,steps,after):
    name=f"state-{robot}-{age}-{s}"
    plan[name]=node(robot,"state",seed=s,age=age,windows=steps,phase="warm",needs=[after])
    return name


def group(plan,robot,source,phase,future,order,arms,count,points,model=None):
    parent=plan[source]
    tag=f"{phase}-{robot}-{parent['age']}-{parent['seed']}-{future}-{order}"
    keys=[]
    for arm in arms:
        k=f"{tag}-{arm}"
        deps=[source]+([model] if model else [])
        plan[k]=node(robot,"branch",state=source,phase=phase,seed=parent["seed"],age=parent["age"],
                     future=future,order=order,arm=arm,updates=count,points=list(points),needs=deps)
        keys.append(k)
    k="pair-"+tag
    plan[k]=node(robot,"pair",phase=phase,seed=parent["seed"],age=parent["age"],
                 future=future,order=order,needs=keys)
    return k


def design(name,pilot_hash=None):
    plan={}
    if name==RECOUNT:
        for robot,(batch,digest) in REPLAY.items():
            k=next(k for k in design(batch) if k.startswith("pair-pilot-"+robot+"-"))
            plan[k]=node(robot,"recount",batch=batch,key=k,hold=[f"../{batch}/lanes-complete.json#plan","==",digest])
        plan["report"]=node("go","summary",after=list(plan))
        return plan
    if name in PILOTS:
        for robot,s,age in PILOTS[name]:
            k="build-"+PY[robot]
            plan[k]=node(robot,"build")
            state=prepare(plan,robot,s,age,1,k)
            group(plan,robot,state,"pilot",0,0,ROLES,2,(2,))
        plan["report"]=node(robot,"summary",after=list(plan))
        return plan
    robot="hand" if name==HAND_RETRY else (MAINS|ACTIVE)[name]
    check(isinstance(pilot_hash,str) and len(pilot_hash)==64,"verified pilot source")
    plan["release"]=node(robot,"release",hold=["../cause28/lanes-complete.json#plan","==",CAUSE])
    build="build-"+PY[robot]
    plan[build]=node(robot,"build",needs=["release"],
                      hold=[f"../{pilot_for(name)}/lanes-complete.json#plan","==",pilot_hash])
    labels={}
    states={}
    for age in AGES[robot]:
        for i,s in enumerate(SEEDS[robot]):
            parent=prepare(plan,robot,s,age,6 if robot=="go" else 2,build)
            states[s,age]=parent
            keys=[]
            for f,o in DRAWS:
                arms=rule.LABELS if (i+o+f)%2==0 else rule.LABELS[::-1]
                keys.append(group(plan,robot,parent,"label",f,o,arms,32,(1,8,32)))
            k=f"label-{age}-{s}"
            plan[k]=node(robot,"label",seed=s,age=age,needs=keys)
            labels[s,age]=k
        subset=[k for (s,a),k in labels.items() if a==age]
        plan[f"effect-{age}"]=node(robot,"effect",age=age,after=subset)
    for g in range(3):
        train=[s for s in SEEDS[robot] if fold(robot,s)!=g]
        test=[s for s in SEEDS[robot] if fold(robot,s)==g]
        plan[f"fit-{g}"]=node(robot,"fit",fold=g,train=train,test=test,
            needs=[k for (s,a),k in labels.items() if s in train])
    # Fresh episode history, action streams, shuffles and disjoint scoring panels.
    for i,s in enumerate(SEEDS[robot]):
        age=448
        k=f"check-{s}"
        plan[k]=dict(plan[states[s,age]],phase="warm-test")
        pairs=[]
        for f,o in ((0,0),(1,1)):
            arms=rule.RULES if (i+o)%2==0 else rule.RULES[::-1]
            pairs.append(group(plan,robot,k,"test",f,o,arms,64 if robot=="go" else 32,
                               (32,64) if robot=="go" else (16,32),model=f"fit-{fold(robot,s)}"))
        plan[f"control-{s}"]=node(robot,"control",seed=s,needs=pairs)
    plan["report"]=node(robot,"summary",after=list(plan))
    return plan


def receipt(root,k):
    r=read(root/f"receipts/{k}.json")
    check(r["id"]==k and r["eligible"] and r["plan"]==sha(root/"plan.json"),"bound "+k)
    return r


def inputs(root,plan):
    # Bind every parent to a signed checkpoint, and the old reference score to its own training data.
    refs={}
    for b in (1,2):
        rec=read(root.parent/f"long23/receipts/b{b}-tile02.json")
        check(rec["verified"] and rec["plan"]==sim.c.h.GPU,"old Go2 training")
        refs.update(rec["models"])
    prior_hand=root.parent/"handshare26"
    for j in plan.values():
        if j["kind"]!="state":
            continue
        s,age=j["seed"],j["age"]
        if j["robot"]=="go":
            ck=sim.c.h.checkpoint(root,s,age)
            h=refs[str(s)]["ck"][str(age)]
            old=root.parent/"history27"
            check(sha(old/"plan.json")==sim.c.full.joined.HISTORY,"history")
            f=old/f"receipts/fit-{age}.json"
            check(read(f)["parents"]==list(sim.c.h.TRAIN) and s not in sim.c.h.TRAIN,"Go2 fit")
        else:
            b=next(i for i,seeds in sim.grip.BLOCKS.items() if s in seeds)
            t=receipt(prior_hand,f"train-{b}-shared")
            check(t["plan"]==sim.grip.HAND and t["mode"]=="pool6","hand history")
            ref=t["observations"][str(s)]["saved"][str(age)]
            h=ref["sha256"]
            ck=sim.grip.path(root,b,s,age)
            j.update(actor=ref["actor"],group=b)
            old=root.parent/"grip27"
            f=old/f"receipts/fit-{age}-{b}.json"
            check(s not in read(f)["source"],"hand fit")
        reg=read(Path(__file__).resolve().parents[1]/f"data/review27/{old.name}.json")
        check(sha(old/"plan.json")==read(f)["plan"]==reg["plan"] and read(f)["eligible"]
              and sha(ck)==h,"frozen parent and fit")
        j.update(parent=h,prior=sha(f))
    return plan


def jobs(root):
    if root.name==RECOUNT:
        for batch,h in REPLAY.values():
            check(sha(root.parent/batch/"plan.json")==h,"frozen replay source")
        return design(RECOUNT)
    pilot=None
    if root.name not in PILOTS:
        check(sha(root.parent/"cause28/plan.json")==CAUSE,"scheduled release")
        folder=root.parent/pilot_for(root.name)
        pilot=sha(folder/"plan.json")
        check(pilot==read(folder/"registration.json")["plan"],"pilot binding")
    return inputs(root,design(root.name,pilot))


def build(root,folder,j):
    if root.name not in PILOTS:
        pilot=root.parent/pilot_for(root.name)
        if root.name==HAND_RETRY:
            # The old owner's blocked pilot is immutable. Never allow two hand cohorts.
            old=root.parent/PILOT
            name=f"pair-pilot-hand-128-{HAND[0]}-0-0"
            check(sha(old/"plan.json")==ORIGINAL and read(old/f"state/{name}.json")["state"]=="blocked",
                  "old hand pilot must remain blocked")
        check(sha(pilot/"plan.json")==j["hold"][2],"pilot plan")
        for src in ("tools/rf_seat28.py","tools/rf_seat_native28.py","robofidelity/seat28.py"):
            check(sha(root/"repo"/src)==sha(pilot/"repo"/src),"unchanged code after pilot")
        name=next(k for k in read(pilot/"registration.json")["order"] if k.startswith("pair-pilot-"+j["robot"]+"-"))
        end=read(pilot/"lanes-complete.json")
        if end["states"][name]!="done":
            return dict(eligible=False,reason="pilot did not pass",pilot=name)
        r=receipt(pilot,name)
        check(r["sham_equal"] and r["plan"]==j["hold"][2],"pilot")
    if j["robot"]=="go":
        return sim.c.measure(root,folder,j)
    import mujoco
    check(mujoco.__version__=="4.2.0","hand core")
    return dict(eligible=True,version=mujoco.__version__)


def state(root,folder,j):
    s=sim.start(root,j)
    before=sim.learner(s)
    rows=[]
    for u in range(-j["windows"],0):
        signals,z=sim.observe(s,j,u)
        seed=sim.stream(j,"roster",u)
        m=rule.decision("base",seed,u,signals)
        data=sim.collect(s,z,m)
        rows.append(dict(noise=sim.stamp(z),request=sim.stamp(m),rollout=sim.stamp(data)))
    state=sim.snapshot(s)
    f=folder/"state.pt"
    s.t.save(state,f)
    sim.restore(s,s.t.load(f,map_location="cpu",weights_only=True))
    check(sim.stamp(state)==sim.stamp(sim.snapshot(s)) and before==sim.learner(s),"warm restart")
    return dict(eligible=True,learner=before,initial=sim.stamp(state),file=sha(f),warm=rows,
                substeps=rule.steps(j["robot"])*len(rows))


def open_state(root,j):
    parent=receipt(root,j["state"])
    source=parent["job"]
    check(all(j[k]==source[k] for k in ("robot","seed","age")) and
          (source["phase"]=="warm-test")== (j["phase"]=="test"),"state identity")
    s=sim.start(root,source)
    f=root/f"runs/{j['state']}/state.pt"
    check(sha(f)==parent["file"],"snapshot identity")
    sim.restore(s,s.t.load(f,weights_only=True,map_location="cpu"))
    check(sim.learner(s)==parent["learner"] and sim.stamp(sim.snapshot(s))==parent["initial"],"common parent")
    return s,parent


def coefficients(root,j):
    import numpy as np
    if j["phase"]!="test":
        return None
    fitted=receipt(root,j["needs"][1])
    spec=fitted["job"]
    check(j["seed"] in spec["test"] and j["seed"] not in spec["train"] and
          spec["fold"]==fold(j["robot"],j["seed"]),"held-out seed")
    return {k:np.asarray(v) for k,v in fitted["coef"].items()}


def branch(root,folder,j):
    import numpy as np
    s,initial=open_state(root,j)
    model=coefficients(root,j)
    trace=[]
    points={}
    raw=bytearray()
    for u in range(j["updates"]):
        start=time.perf_counter()
        inputs,z=sim.observe(s,j,u)
        seed=sim.stream(j,"roster",u)
        m=rule.decision(j["arm"],seed,u,inputs,model)
        raw.extend(rule.validate(m,s.env.n))
        if not u:
            first=dict(input=sim.stamp(inputs),noise=sim.stamp(z[0]),seed=seed)
            np.savez_compressed(folder/"inputs.npz",**inputs)
        ready=time.perf_counter()
        data=sim.collect(s,z,m)
        done=time.perf_counter()
        order=sim.update(s,j,u,data)
        updated=time.perf_counter()
        trace.append(dict(noise=sim.stamp(z),order=order,request=sim.stamp(m),actor=sim.stamp(s.net.actor.state_dict()),
                          substeps=rule.steps(j["robot"]),prep_s=ready-start,rollout_s=done-ready,learn_s=updated-done))
        if u+1 in j["points"]:
            ck=folder/f"actor-{u+1}.pt"
            actor=sim.save_actor(s,ck)
            begin=time.perf_counter()
            verdict=sim.judge(s,ck,j["phase"]=="test")
            check(actor==trace[-1]["actor"]==verdict["actor"],"external actor")
            points[str(u+1)]=dict(sha256=sha(ck),score=verdict,judge_s=time.perf_counter()-begin)
            print(j["phase"],j["robot"],j["seed"],j["arm"],u+1,verdict["values"],flush=True)
    (folder/"requests.bin").write_bytes(raw)
    write(folder/"trace.json",trace)
    return dict(eligible=True,parent=initial["initial"],learner=initial["learner"],first=first,
                inputs=sha(folder/"inputs.npz"),requests=sha(folder/"requests.bin"),trace=sha(folder/"trace.json"),
                points=points,substeps=rule.steps(j["robot"])*len(trace),final=sim.learner(s),
                selection_and_train_s=sum(r["prep_s"]+r["rollout_s"]+r["learn_s"] for r in trace))


def audit_one(root,k,r):
    import numpy as np
    j=r["job"]
    folder=root/"runs"/k
    for file,field in (("inputs.npz","inputs"),("requests.bin","requests"),("trace.json","trace")):
        check(sha(folder/file)==r[field],"raw "+field)
    with np.load(folder/"inputs.npz",allow_pickle=False) as data:
        x={s:data[s] for s in data.files}
    check(sim.stamp(x)==r["first"]["input"],"input identity")
    n=rule.WIDTH[j["robot"]]
    blob=(folder/"requests.bin").read_bytes()
    check(len(blob)==j["updates"]*rule.ROLL*n//8,"request length")
    requests=np.unpackbits(np.frombuffer(blob,dtype=np.uint8),bitorder="little").reshape(-1,32,n).astype(bool)
    rows=read(folder/"trace.json")
    check(len(rows)==len(requests)==j["updates"] and r["substeps"]==len(rows)*rule.steps(j["robot"]),"work")
    model=coefficients(root,j)
    for u,(m,row) in enumerate(zip(requests,rows,strict=True)):
        rule.validate(m,n)
        check(row["request"]==sim.stamp(m) and row["substeps"]==rule.steps(j["robot"]),"recorded request")
        if u==0 or j["phase"]!="test" or j["arm"] in ("base","rotate"):
            check(np.array_equal(m,rule.decision(j["arm"],sim.stream(j,"roster",u),u,x,model)),"schedule replay")
    check(set(r["points"])==set(map(str,j["points"])),"endpoint list")
    for t,z in r["points"].items():
        check(z["sha256"]==sha(folder/f"actor-{t}.pt") and z["score"]["actor"]==rows[int(t)-1]["actor"],"binding")
        raw=z["score"]["detail"]["raw"]
        if j["robot"]=="hand":
            detail=z["score"]["detail"]
            check(sim.hand_detail(detail["panels"],raw)==detail,"hand error counts")
            counts=[sum(p[key] for p in raw) for key in ("success","drop","limit")]
        else:
            counts=[int(raw["mask"],16).bit_count(),sum(bool(i&1) for i in raw["reason"]),
                    sum(bool(i&2) for i in raw["reason"])]
        check(counts==z["score"]["values"],"score verification")
    return x,requests,rows


def pair(root,j):
    import numpy as np
    common=set()
    results={}
    audit={}
    masks={}
    for k in j["needs"]:
        r=receipt(root,k)
        spec=r["job"]
        arm=spec["arm"]
        check(all(spec[q]==j[q] for q in ("robot","phase","seed","age","future","order")),"paired input")
        x,m,trace=audit_one(root,k,r)
        common.add((r["parent"],r["learner"],r["first"]["input"],r["first"]["noise"],r["first"]["seed"],
                    tuple((p["noise"],p["order"]) for p in trace)))
        masks[arm]=m
        results[arm]={u:z["score"]["values"] for u,z in r["points"].items()}
        audit[arm]=(r["final"],r["requests"],[p["actor"] for p in trace],
                    [v["score"] for v in r["points"].values()])
    check(len(common)==1 and len(results)==len(j["needs"]),"fork did not share state, actions, noise or optimization order")
    parent,init,obs,noise,seed,_=common.pop()
    n=rule.WIDTH[j["robot"]]
    if j["phase"]=="test":
        check(set(results)==set(rule.RULES),"comparison")
        changes={a:[int((u!=v).sum()//2) for u,v in zip(m,masks["base"])] for a,m in masks.items() if a!="rotate"}
        for a,size in (("gain1",1),("gain16",16),("safe16",16),("reverse16",16)):
            check(set(changes[a])<={0,32*size},"per-window exchange budget")
        return dict(eligible=True,results=results,change_world_actions=changes,parent=parent,observation=obs)
    pilot=j["phase"]=="pilot"
    check(set(results)==set(ROLES if pilot else rule.LABELS),"branch coverage")
    check(all(np.array_equal(m[1:],masks["base"][1:]) for m in masks.values()),"only the first update may change")
    same=not pilot or audit["base"]==audit["copy"]
    diffs={}
    menus,_=rule.proposal(n,seed)
    for name,size in rule.SIZES.items():
        # [update, action, world]. Check outgoing and incoming seats on all 32 actions.
        a,b=masks["base"][0],masks[name][0]
        check(((a&~b).sum(axis=-1)==size).all() and ((b&~a).sum(axis=-1)==size).all(),
              "exchange count")
        left,right=menus["base"],menus[name]
        d=rule.difference(x["x"],left,right)
        ranks={}
        for metric in ("prior","event"):
            rank=np.empty(n,dtype=float)
            rank[np.argsort(-x[metric],kind="stable")]=np.arange(n-1,-1,-1)
            ranks[metric]=float(rank[right].sum()-rank[left].sum())
        diffs[name]=dict(x=d.tolist(),ranks=ranks,delta={
            u:rule.contrast(results["base"][u],v,j["robot"]) for u,v in results[name].items()})
    return dict(eligible=same,sham_equal=same if pilot else None,parent=parent,learner=init,observation=obs,
                first_noise=noise,seed_draw=seed,results=results,contrasts=diffs)


def recount(root,j):
    """Read only signed raw runs. Never edit the original failed pairing or retry the optimizer."""
    robot,old_key=j["robot"],j["key"]
    batch,digest=REPLAY[robot]
    old=root.parent/batch
    end=read(old/"lanes-complete.json")
    check(j["batch"]==batch and sha(old/"plan.json")==end["plan"]==digest==j["hold"][2],"raw source")
    plan=read(old/"plan.json")
    registration=read(Path(__file__).resolve().parents[1]/f"data/review28/{batch}.json")
    check(registration==read(old/"registration.json") and registration["plan"]==digest,"pilot registration")
    spec=plan["jobs"][old_key]
    check(spec==design(batch)[old_key] and spec["robot"]==robot and
          end["states"][old_key]=="failed","no replacement for a successful or incomplete pair")
    error=old/f"logs/{old_key}.log"
    check(error.read_text().strip().endswith("ValueError: exchange count"),"unexpected pilot failure")
    for path in ("robofidelity/seat28.py","tools/rf_seat28.py","tools/rf_seat_native28.py"):
        check(sha(old/"repo"/path)==plan["pins"][path],"pilot inputs")
    check(sha(root/"repo/robofidelity/seat28.py")==plan["pins"]["robofidelity/seat28.py"],"decision code")
    ids={}
    for k in spec["needs"]:
        r=receipt(old,k)
        check(end["states"][k]=="done" and r["job"]==plan["jobs"][k]==design(batch)[k],"verified branch")
        p=r["job"]["state"]
        state=receipt(old,p)
        check(end["states"][p]=="done" and state["job"]==plan["jobs"][p] and
              state["file"]==sha(old/f"runs/{p}/state.pt") and r["parent"]==state["initial"] and
              r["learner"]==state["learner"],"verified parent")
        ids[k]=sha(old/f"receipts/{k}.json")
    answer=pair(old,spec)
    return dict(**answer,source_plan=digest,source_receipts=ids,error_sha256=sha(error),
                recover_only=True,learning_updates=0)


def label(root,j):
    import numpy as np
    rows=[receipt(root,k) for k in j["needs"]]
    check(len(rows)==4 and {(r["job"]["future"],r["job"]["order"]) for r in rows}==set(DRAWS),"repeats")
    check(len({tuple(r[q] for q in ("parent","learner","observation","first_noise","seed_draw"))
               for r in rows})==1,"different first decision")
    samples=[]
    for arm in rule.SIZES:
        v=[r["contrasts"][arm] for r in rows]
        check(all(p["x"]==v[0]["x"] and p["ranks"]==v[0]["ranks"] for p in v),"leakage")
        mean={t:np.mean([p["delta"][t] for p in v],0).tolist() for t in ("1","8","32")}
        samples.append(dict(seed=j["seed"],age=j["age"],size=arm,x=v[0]["x"],ranks=v[0]["ranks"],
                            delta=mean["32"],curve=mean,replicates=[p["delta"]["32"] for p in v]))
    return dict(eligible=True,samples=samples)


def fit(root,j):
    records=[s for k in j["needs"] for s in receipt(root,k)["samples"]]
    check({(s["seed"],s["age"],s["size"]) for s in records}==
          {(i,t,q) for i in j["train"] for t in AGES[j["robot"]] for q in rule.SIZES},"balanced training")
    return dict(eligible=True,coef=rule.fit(records,j["train"],j["test"]),regularization=rule.RIDGE,
                samples=len(records),target="32-update independent performance and risks")


def control(root,j):
    import numpy as np
    pairs=[receipt(root,k) for k in j["needs"]]
    check(len(pairs)==2 and {(p["job"]["order"],p["job"]["future"]) for p in pairs}=={(0,0),(1,1)}
          and len({p["parent"] for p in pairs})==1,"deployment draws")
    result={}
    for arm in rule.RULES:
        result[arm]={t:np.mean([p["results"][arm][t] for p in pairs],0).tolist()
                     for t in pairs[0]["results"][arm]}
    return dict(eligible=True,results=result)


def summary(root,j):
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    missing={k:v for k,v in states.items() if v!="done"}
    result=dict(eligible=not missing,counts=dict(Counter(states.values())),missing=missing,
                formal_speedup=None,scope="CPU development contrasts. No GPU timing or qualification.")
    if missing:
        return result
    if root.name in PILOTS or root.name==RECOUNT:
        pilots=[receipt(root,k) for k in states if k.startswith("pair-pilot-")]
        expected=len(REPLAY) if root.name==RECOUNT else len(PILOTS[root.name])
        check(len(pilots)==expected and all(x["sham_equal"] for x in pilots),"pilot controls")
        return dict(**result,sham_equal=True)
    import numpy as np
    robot=j["robot"]
    ids=SEEDS[robot]
    blocks=1 if robot=="go" else 2
    def estimate(values):
        a=np.array(values).reshape(blocks,-1,3)
        check(len(values)==len(ids) and np.isfinite(a).all(),"complete outcomes")
        return {field:review.summary(np.zeros_like(a[:,:,i]),a[:,:,i]) for i,field in
                enumerate(("success_pp","risk_pp","limit_pp"))}
    if j["kind"]=="effect":
        samples={r["job"]["seed"]:r["samples"] for r in (receipt(root,k) for k in states)}
        out={}
        for arm in rule.SIZES:
            rows=[next(x for x in samples[s] if x["size"]==arm) for s in ids]
            methods={}
            for method in ("prior","event"):
                ranking=np.array([x["ranks"][method] for x in rows])
                diff=np.array([x["delta"] for x in rows])
                effects=estimate(.5*np.sign(ranking[:,None])*diff)
                # Uniform single exchange: derivative at zero for raw ordinal ranks,
                # normalized by the standard deviation of the total roster rank.
                if arm=="one":
                    n=rule.WIDTH[robot]
                    p=rule.K/n
                    sd=math.sqrt(rule.K*(n-rule.K)*(n+1)/12)
                    effects["local_slope"]=estimate((n*p*(1-p)/(2*sd))*ranking[:,None]*diff)
                methods[method]=effects
            signs=np.array([r["replicates"] for r in rows])[:,:,0]
            out[arm]=dict(versus_coin=methods,sign_reversal=int(((signs.min(1)<0)&(signs.max(1)>0)).sum()),
                          strict_ties=int((signs==0).sum()),paired_draws=int(signs.size))
        return dict(**result,exchange=out)
    # Estimate single-decision value on held identities separately from deploying every time.
    estimates={}
    for age in AGES[robot]:
        by_arm={arm:[] for arm in rule.SIZES}
        for s in ids:
            model=receipt(root,f"fit-{fold(robot,s)}")
            check(s not in model["job"]["train"] and s in model["job"]["test"],"out-of-fold labels")
            for row in receipt(root,f"label-{age}-{s}")["samples"]:
                arm=row["size"]
                p=np.asarray(row["x"])@np.asarray(model["coef"][arm])
                by_arm[arm].append(.5*np.sign(p[0])*np.asarray(row["delta"]))
        estimates[str(age)]={k:estimate(v) for k,v in by_arm.items()}
    controls={s:receipt(root,f"control-{s}")["results"] for s in ids}
    usage={}
    for k in states:
        if k.startswith("pair-test-"):
            for arm,changes in receipt(root,k)["change_world_actions"].items():
                counter=usage.setdefault(arm,Counter())
                counter.update(dict(windows=len(changes),changed=sum(x>0 for x in changes),
                                    replaced_world_actions=sum(changes)))
    pairs=[(m,"base") for m in rule.RULES if m!="base"]+[
        ("gain16",r) for r in ("reverse16","prior","event","rotate","safe16","all")]
    out={}
    for name,ref in pairs:
        entries={}
        for t in controls[ids[0]][name]:
            delta=[rule.contrast(controls[s][ref][t],controls[s][name][t],robot) for s in ids]
            entries[t]=dict(**estimate(delta),per_id={str(s):v for s,v in zip(ids,delta)})
        out[name+"-vs-"+ref]=entries
    return dict(**result,contrasts=out,held_exchange_vs_coin=estimates,changed=usage,
                primary="gain16-vs-base",identities=list(ids),
                terminal=64 if robot=="go" else 32,
                interval_scope="Exploratory identity resampling with the cross-fitted models held fixed.")


def measure(root,folder,job):
    kind=job["kind"]
    if root.name in PILOTS or root.name==RECOUNT:
        check(os.sched_getscheduler(0)==os.SCHED_IDLE,"idle CPU only")
    if kind=="recount":
        return recount(root,job)
    if kind=="release":
        prior=root.parent/"cause28"
        check(sha(prior/"plan.json")==read(prior/"lanes-complete.json")["plan"]==CAUSE,"released CPU")
        return dict(eligible=True,upstream=CAUSE)
    if kind=="build":
        return build(root,folder,job)
    if kind=="state":
        return state(root,folder,job)
    if kind=="branch":
        return branch(root,folder,job)
    if kind=="pair":
        return pair(root,job)
    if kind=="label":
        return label(root,job)
    if kind=="fit":
        return fit(root,job)
    if kind=="control":
        return control(root,job)
    check(kind in ("effect","summary"),"unknown job")
    result=summary(root,job)
    write(folder/"comparison.json",result)
    return result
