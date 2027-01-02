"""Compute two fixed precision doses and test the cost of changing only the warp assignment."""
from __future__ import annotations

from pathlib import Path

from robofidelity import width02 as engine
from tools import rf_online02 as online,rf_isolate02 as isolate
from tools.rf_pool import check,read,write,sha
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
QUOTAS=engine.QUOTAS
NAMES=("fixed","aligned")
METHODS=("random","signed","physical","mixed")
DOSE={"medium02":192,"half02":256}
SEEDS=list(online.control.NEW[1])


def spec(label,quota,method,length=12):
    return dict(kind="train" if length==512 else "pilot",arm="priced",route="seven-small",
                config=label,seeds=SEEDS,cohort=1,rule=method,layout="direct",interval=32,
                python="py42",updates=length,fixed_quota=quota,needs=["compile"])


def setup(fp):
    return dict(kind="kernel",cpu=True,reference=fp,cohort=1,parent="roster02",
                hold=["../roster02/lanes-complete.json#plan","==",fp])


def design(fp,reference,fixture):
    plan=dict(compile=setup(fp),build=dict(kind="build",cpu=True))
    for q in QUOTAS:
        plan[f"probe-{q}"]=dict(kind="replay",quota=q,fixture=fixture,needs=["compile","build"])
    sequence=[(mode,q) for q in QUOTAS for mode in NAMES]
    for i,order in ((1,sequence),(2,sequence[::-1])):
        for mode,q in order:
            name=mode+str(q)
            j=spec(name,q,"signed")
            j["mapping"]=mode
            if mode=="aligned":
                j["needs"].append(f"probe-{q}")
            plan[f"p{i}-{name}"]=j
    for q in QUOTAS:
        plan[f"select-{q}"]=dict(kind="select",cpu=True,quota=q,reference=reference,
            after=["compile","build",f"probe-{q}",*[f"p{i}-{m}{q}" for i in (1,2) for m in NAMES]])
    plan["report"]=dict(kind="summary",cpu=True,after=list(plan))
    return plan


def dose_design(k,ref,screen):
    active=METHODS if k==192 else METHODS[::-1]
    plan=dict(compile=setup(ref),choice=dict(kind="choice",cpu=True,screen=screen,quota=k,
              hold=["../width02/lanes-complete.json#plan","==",screen]))
    for turn,order in ((1,active),(2,active[::-1])):
        for a in order:
            plan[f"p{turn}-{a}"]=dict(spec(a,k,a),needs=["compile","choice"])
    for a in active:
        plan["gate-"+a]=dict(kind="gate",cpu=True,config=a,needs=[f"p1-{a}",f"p2-{a}"])
    previous=[]
    for a in active:
        plan[a]=dict(spec(a,k,a,512),needs=["compile","choice","gate-"+a],after=previous)
        judges=[]
        for u in online.STEPS:
            key=f"{a}-u{u}"
            plan[key]=dict(kind="judge",python="py40",cohort=1,source=a,step=u,needs=[a])
            judges.append(key)
        plan[a+"-report"]=dict(kind="outcome",source=a,cpu=True,needs=[a,*judges])
        previous=[a+"-report"]
    plan["report"]=dict(kind="summary",cpu=True,after=list(plan))
    return plan


def jobs(root):
    def pin(name):
        d=root.parent/name
        h=sha(d/"plan.json")
        check(h==read(d/"registration.json")["plan"],"prerequisite")
        return h
    a=root.parent/"arena02/repo"
    for f in ("tools/rf_wide.py","tools/rf_graph26.py","tools/rf_budget27.py","tools/rf_e26.py",
              "robofidelity/credit02.py","robofidelity/guard26.cu","robofidelity/checked26.py",
              "robofidelity/residual26.py","robofidelity/graph26.py"):
        check(sha(a/f)==sha(ROOT/f),"trained plant changed")
    if root.name=="width02":
        return design(pin("roster02"),pin("arena02"),pin("isolate02"))
    for f in ("robofidelity/width02.py","tools/rf_online02.py","robofidelity/roll02.py","tools/rf_width02.py"):
        check(sha(root.parent/"width02/repo"/f)==sha(ROOT/f),"screen changed")
    return dose_design(DOSE[root.name],pin("roster02"),pin("width02"))


def lib(root):
    d=root.parent/"width02"
    path=d/"runs/build/width02.so"
    check(sha(path)==receipt(d,"build")["binary"],"launch library")
    return path


def probe(root,folder,j):
    """Give both mappings the exact same inputs; compare the full feedback, accepted and replayed state."""
    import torch as t
    import numpy as np
    t.set_num_threads(1)
    q=j["quota"]
    ref=root.parent/"isolate02"
    path=ref/"runs/record/inputs.npz"
    row=receipt(ref,"record")
    check(row["inputs"]==sha(path) and isolate.binding(ref)==j["fixture"],"immutable fixture")
    observations=[]
    diffs=[]
    with isolate.simulator(root,folder,"plain42") as pool,np.load(path,allow_pickle=False) as bank:
        world=pool.sim
        world.rule="width02"
        world.private_quota.fill_(q)
        split=engine.Width(world,lib(root),q)
        def get(i,k):
            return t.from_numpy(bank[f"{i}-{k}"]).to(pool.device)
        flat=get(0,"sub")
        tie=t.from_numpy(np.random.default_rng(2740801).permutation(24*512)).to(pool.device)
        ordering=t.argsort((flat.long()*flat.numel()+tie).reshape(24,512),dim=1,descending=True,stable=True)
        request=t.full((24,512),2,dtype=t.int32,device=pool.device).scatter_(1,ordering[:,:q],10).flatten()
        check(q!=128 or t.equal(request,flat),"original assignment")
        ids=t.arange(len(flat),device=pool.device)
        for i in range(32):
            inputs={k:get(i,k) for k in (*world.carry(),"action","bias","down")}
            check(t.equal(get(i,"sub"),flat),"fixture changed")
            def replay(active):
                if active:
                    split.activate()
                for k,v in world.carry().items():
                    v.copy_(inputs[k])
                world.sub.copy_(request)
                world.pre=world.sub.clone()
                world.step(inputs["action"],inputs["bias"],inputs["down"])
                if active:
                    split.restore()
                req,flags,it,warning=world.ledger[-1]
                check(t.equal(req,request),"wrong request")
                selected={**isolate.selected(world,ids),"flags":flags.clone(),"iterations":it.clone(),
                          "cap_counts":world.solver.reached.clone(),"gaps":world.solver.peak.clone()}
                return selected
            a=replay(False)
            b=replay(True)
            if q==128:
                check(isolate.digest([a["flags"]])==row["frames"][i]["mask"],"known first action")
            for k,x in a.items():
                z=b[k]
                check(t.isfinite(x).all().item() and t.isfinite(z).all().item(),"nonfinite replay")
                if not t.equal(x,z):
                    mismatched=(x!=z).reshape(len(x),-1).any(1)
                    ix=int(t.nonzero(mismatched)[0,0])
                    diffs.append(dict(tick=i,field=k,count=int(mismatched.sum()),policy=ix//512,world=ix%512,
                                      peak=float((x.double()-z.double()).abs().max())))
            observations.append(dict(tick=i,original=isolate.digest(a.values()),aligned=isolate.digest(b.values()),
                     general=[int((v["flags"]!=0).sum()) for v in (a,b)]))
        check(split.counts=={3:32,4:32,5:32} and len(world.ledger)==64,"launch count")
    return dict(eligible=not diffs and all(v["original"]==v["aligned"] for v in observations),
                observations=observations,first=diffs[0] if diffs else None,changes=diffs,
                high_worlds=24*q,actions=32,fixture=row["inputs"],formal_speedup=None)


def route(same,baseline,candidate):
    """Calibrate on both orders. The original routing stays available if widening changes any output."""
    check(len(baseline)==2 and all(v>0 for v in baseline),"two baseline clocks")
    return "aligned" if same and len(candidate)==2 and all(0<a<.99*b for a,b in zip(candidate,baseline,strict=True)) else "fixed"


def select(root,j):
    q=j["quota"]
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    fixed=[f"p{i}-fixed{q}" for i in (1,2)]
    alt=[f"p{i}-aligned{q}" for i in (1,2)]
    if not all(states[k]=="done" for k in fixed):
        return dict(eligible=False,reason="original route missing",states=states)
    reference=online.match(root,fixed[0],root,fixed[1])
    status=reference["eligible"]
    peer=None
    if q==128:
        d=root.parent/"arena02"
        check(isolate.binding(d)==j["reference"],"original 128")
        if read(d/"lanes-complete.json")["states"]["p1-signed"]!="done":
            return dict(eligible=False,reason="128 origin missing",states=states)
        peer=online.match(root,fixed[0],d,"p1-signed")
        status=status and peer["eligible"]
    eligible=all(states[k]=="done" for k in alt)
    repeats=[online.match(root,k,root,fixed[i]) for i,k in enumerate(alt)] if eligible else []
    same=eligible and all(r["eligible"] for r in repeats)
    def meter(k):
        t=receipt(root,k)
        return t["inside_s"]-t["initialized_s"]
    original=[meter(k) for k in fixed]
    candidate=[meter(k) for k in alt] if eligible else []
    chosen=route(same,original,candidate)
    return dict(eligible=status,quota=q,selected=chosen,repeat=reference,control=peer,aligned=repeats,
                baseline_s=original,aligned_s=candidate,same=same,states=states,formal_speedup=None)


def choice(root,j):
    d=root.parent/"width02"
    end=read(d/"lanes-complete.json")
    check(isolate.binding(d)==j["screen"],"meter source")
    key="select-"+str(j["quota"])
    if any(end["states"][s]!="done" for s in ("select-128",key)):
        return dict(eligible=False,reason="same inputs and original routes not established")
    chosen=receipt(d,key)
    # Charge the complete screening run to the cold clock, even if it selects the old route.
    measured=[receipt(d,k) for k,v in end["states"].items() if v=="done"]
    other=[read(d/f"receipts/{k}.json") for k,v in end["states"].items() if v=="negative"]
    if any(v=="failed" for v in end["states"].values()):
        return dict(eligible=False,reason="incomplete measurement costs")
    check(all(r["plan"]==end["plan"] for r in other),"late negative")
    record=receipt(root.parent/"isolate02","record")
    start=record["seconds"]
    return dict(eligible=True,selected=chosen["selected"],quota=j["quota"],
                collection_s=start,screen_s=sum(r["seconds"] for r in measured+other),
                select_hash=sha(d/f"receipts/{key}.json"))


def train(root,folder,j):
    mode=j.get("mapping")
    q=j["fixed_quota"]
    if mode is None:
        r=receipt(root,"choice")
        check(r["quota"]==q,"budget switch")
        mode=r["selected"]
    check(mode in NAMES,"routing")
    engines=[]
    def bind(sim):
        unit=engine.Width(sim,lib(root),q)
        engines.append(unit)
        unit.activate()
    r=online.train(root,folder,j,bind if mode=="aligned" else None,quota=q)
    if engines:
        check(len(engines)==1 and set(engines[0].counts.values())=={32*j["updates"]},"aligned kernels")
        engines[0].restore()
    check((mode=="aligned")==bool(engines),"actual solver path")
    check(r["high"]*512==q*r["work"] and r["requested_steps"]*512==(512*20+80*q)*r["work"],"substeps")
    record=read(folder/"physics.json")
    record.update(warp_slots_per_policy=q if engines else 128,chosen_mapping=mode,
                  extension=sha(lib(root)) if engines else None)
    write(folder/"physics.json",record)
    return dict(**{k:v for k,v in r.items() if k!="physics"},physics=sha(folder/"physics.json"),
                mapping=mode,quota=q)


def measure(root,folder,j):
    kind=j["kind"]
    if kind=="kernel":
        return online.setup(root,folder,j)
    if kind=="build":
        return engine.build(folder)
    if kind=="replay":
        return probe(root,folder,j)
    if kind=="select":
        return select(root,j)
    if kind=="choice":
        return choice(root,j)
    if kind in ("pilot","train"):
        return train(root,folder,j)
    if kind in ("judge","gate"):
        return online.measure(root,folder,j)
    if kind=="outcome":
        result=online.outcome(root,j)
        tariff=receipt(root,"choice")
        charge=tariff["collection_s"]+tariff["screen_s"]+tariff["seconds"]
        b=result["online_with_setup"]
        t=receipt(root,j["source"])
        result.update(quota=t["quota"],mapping=t["mapping"],calibration_s=charge,
                      first_use_s=None if b is None else b+charge,formal_speedup=None)
    else:
        check(kind=="summary","stage")
        states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
        if root.name=="width02":
            cases={str(q):receipt(root,f"select-{q}") for q in QUOTAS if states[f"select-{q}"]=="done"}
            result=dict(eligible=len(cases)==len(QUOTAS),paths=cases,states=states,formal_speedup=None)
        else:
            comparisons={a:receipt(root,a+"-report") for a in METHODS if states[a+"-report"]=="done"}
            result=dict(eligible=len(comparisons)==len(METHODS),states=states,
                        solutions={a:{k:v[k] for k in ("quota","mapping","calibration_s","n","retained","control",
                            "train_s","first_use_s","online_with_setup","wall_s")} for a,v in comparisons.items()},
                        formal_speedup=None)
    write(folder/"comparison.json",result)
    return result
