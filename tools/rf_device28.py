"""Independent GPU deployments for version substitution, closed-loop routing and layout controls."""
from __future__ import annotations
from collections import Counter
from contextlib import ExitStack, contextmanager
import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools import rf_full27 as full, rf_budget27 as b, rf_relay26 as relay, rf_twin27 as replay
from robofidelity import budget27 as policy, twin27 as twin, relay26 as backend, router27
from tools.rf_pool import sha,read,write,check

ROOT=Path(__file__).resolve().parents[1]
IDS=tuple(full.ROSTER)
POINTS=tuple(full.STEPS)
# Each method is a private allocator, a physical route and one of three independent schedules.
STACK={"stack40":("high","stock40","direct"),"stack42":("high","stock42","direct")}
GRID={f"{rule}-{path}-{layout}":(rule,path,layout)
      for rule in ("fixed","shuffle") for path in ("generic","coarse") for layout in ("direct","dynamic")}
WIDTH={f"price-{layout}":("priced","seven",layout) for layout in ("direct","dynamic","waves")}
WIDTH.update({f"constant-{layout}":("fixed","seven",layout) for layout in ("dynamic","direct")})
SETS={"stack28":STACK,"route28":GRID,"layout28":WIDTH}
LONG={"stack28":tuple(STACK),
      "route28":("fixed-coarse-direct","fixed-generic-direct","shuffle-coarse-direct","fixed-coarse-dynamic"),
      "layout28":("constant-dynamic","price-direct","price-waves","price-dynamic","constant-direct")}


def design(name):
    plan={"compile":dict(kind="source",cpu=True)}
    if name=="stack28":
        for key in STACK:
            plan["probe-"+key]=dict(kind="probe",python="py"+key[-2:],version=key[-2:],needs=["compile"])
        plan["replay"]=dict(kind="replay",python="py42",needs=["probe-stack40","probe-stack42"])
    if name=="route28":
        for width in (16,24):
            plan[f"guard-{width}"]=dict(kind="guard",mode="coarse",policies=width,needs=["compile"])
    def job(key,n):
        rule,route,layout=SETS[name][key]
        needs=["compile"]
        if route=="coarse":
            needs.append("guard-24" if layout=="direct" else "guard-16")
        return dict(kind="pilot" if n==12 else "train",config=key,rule=rule,path=route,layout=layout,
                    seeds=list(IDS),updates=n,python="py40" if route=="stock40" else "py42",needs=needs)
    pilots=[]
    for block,seq in enumerate((list(SETS[name]),list(SETS[name])[::-1]),1):
        for key in seq:
            k=f"p{block}-{key}"
            plan[k]=job(key,12)
            pilots.append(k)
    for key in LONG[name]:
        plan["gate-"+key]=dict(kind="gate",cpu=True,config=key,after=pilots)
    previous=None
    for key in LONG[name]:
        tr=job(key,512)
        tr["needs"].append("gate-"+key)
        tr["after"]=[previous] if previous else []
        plan[key]=tr
        exams=[]
        for u in POINTS:
            k=f"{key}-u{u}"
            plan[k]=dict(kind="judge",python="py40",source=key,step=u,needs=[key])
            exams.append(k)
        previous=key+"-report"
        plan[previous]=dict(kind="outcome",cpu=True,source=key,needs=[key,*exams])
    plan["report"]=dict(kind="summary",cpu=True,after=list(plan))
    return plan


def jobs(root):
    full.jobs(root)
    if root.name=="route28":
        replay.source(root)
    return design(root.name)


@contextmanager
def plant_version(version):
    from tools import rf_wide as wide
    old=wide.Plant.__init__
    def plant(p,n,a,device):
        a.stack=version
        a.allow_slow=version=="4.0.0"
        old(p,n,a,device)
    with patch.object(wide.Plant,"__init__",plant):
        yield


class Split(policy.Demand):
    """Only low world IDs enter the custom solver. All high requests execute on the ordinary graph."""
    def __init__(self,p,*args,**kwargs):
        import torch as t
        from tools import rf_wide as wide
        super().__init__(p,*args,**kwargs)
        check(self.method in ("fixed","random") and self.setting=="strict","fixed private roster")
        twin.provision(SimpleNamespace(a=p.a,device=p.device,sim=self))
        cfg=copy.copy(p.a)
        cfg.dt=.2
        plant=wide.Plant(self.n//4,cfg,p.device)
        self.ordinary=SimpleNamespace(general={10:plant},padding={10:t.ones(plant.n,dtype=t.bool,device=p.device)})

    def step(self,action,bias,down):
        twin.hybrid(self,self.ordinary,action,bias,down,"coarse")
        self.solver.log.append((self.solver.peak.clone(),self.solver.reached.clone()))
        # Inactive high rows carry the kernel skip sentinel. Do not count it as a negative iteration.
        self.ledger[-1][2].clamp_min_(0)

    def audit(self):
        import torch as t
        queues=list(self.calls)
        check(len(self.ledger)==32 and bool(t.stack([
            ((flag==32)==(req==10)).all() for req,flag,_,_ in self.ledger]).all()),"direct coverage")
        meta=backend.Relay.audit(self)
        for k,row in meta["tier"].items():
            calls=[(n,c) for tier,n,c in queues if str(tier)==k]
            check(len(calls)==32 and all((n==c==self.n//4 if k=="10" else
                c==router27.dispatch_capacity(n,twin.PROFILES["narrow"])) for n,c in calls),"launch plan")
            actual=router27.accounting(calls)
            check(actual["requested"]==row["requested"],"replay budget")
            row.pop("capacity")
            row.update(actual)
        check(meta["high"]==self.n*8 and bool((self.private_quota==128).all()),"private budget")
        # attempts is logical requested work, never report it as measured physical cost.
        return dict(**meta,quota=self.private_quota.tolist(),ages=self.ages,gains=self.gains.cpu().tolist(),
                    direct_high=meta["high"],protected_steps=20*24*self.n,
                    low_replay=meta["general"]-meta["high"])


def shuffle_allocator(score,cost,price,rule,alt=None):
    check(rule=="random" and alt is not None,"private random order")
    return allocate(alt,cost,price,"fixed")


allocate=policy.allocate


def execute(root,folder,j):
    # All paths use the original 24-identity learner, PPO clock and recording code.
    path,rule=j["path"],j["rule"]
    source=read(root/"receipts/compile.json")
    table=b.decode(source) if rule!="high" else None
    internal="random" if rule=="shuffle" else rule
    arm="stock" if path.startswith("stock") else "noA" if path=="generic" else internal
    route={"coarse":"strict-two","seven":"seven-small"}.get(path,path)
    with ExitStack() as ctx:
        if path.startswith("stock"):
            ctx.enter_context(plant_version("4.0.0" if path=="stock40" else "4.2.0"))
        if path=="generic":
            ctx.enter_context(patch.dict(b.METHOD,{"noA":internal}))
        if path=="coarse":
            ctx.enter_context(twin.profiles())
            ctx.enter_context(patch.object(policy,"Demand",Split))
            ctx.enter_context(patch.object(relay.rf_bridge26,"library",lambda _:verified_kernel(root)))
        if rule=="shuffle":
            ctx.enter_context(patch.object(policy,"allocate",shuffle_allocator))
        rec=b.train(root,folder,dict(j,arm=arm),layout=j["layout"],route=route,table=table)
    check(rule=="priced" or rec["high"]==rec["work"]//(1 if rule=="high" else 4),"precision amount")
    meta=read(folder/"physics.json")
    meta.update(method=j["config"],allocator=rule,solver_path=path,
                low_ms=None if rule=="high" else 1.,stack="4.0.0" if path=="stock40" else "4.2.0")
    write(folder/"physics.json",meta)
    rec.update(physics=sha(folder/"physics.json"),calibration=source["costs"] if rule!="high" else {})
    if j["updates"]==512:
        actual={s:xs[:12] for s,xs in relay.tracefile(folder,rec).items()}
        diffs=[]
        for block in (1,2):
            k=f"p{block}-"+j["config"]
            pilot=read(root/f"receipts/{k}.json")
            diffs.append(relay.mismatch(relay.tracefile(root/"runs"/k,pilot),actual))
        rec.update(exact_prefix=not any(diffs),pilot_first=diffs)
    return rec


def verified_kernel(root):
    file=root.parent/"resume27/runs/compile/guarded.so"
    check(sha(file)==replay.KERNEL,"protected strict binary")
    return file


def gate(root,j):
    name=root.name
    key=j["config"]
    rule,path,layout=SETS[name][key]
    peers=[k for k,v in SETS[name].items() if v[:2]==(rule,path)]
    def keypair(k):
        return [f"p{i}-{k}" for i in (1,2)]
    needed=[n for k in peers for n in keypair(k)]
    bad=[n for n in needed if read(root/f"state/{n}.json")["state"]!="done"]
    if bad:
        return dict(eligible=False,missing=bad)
    def compare(a,bkey):
        r=[read(root/f"receipts/{k}.json") for k in (a,bkey)]
        check(all(v["plan"]==sha(root/"plan.json") for v in r),"pilot plan")
        return b.compare(root/"runs"/a,r[0],root/"runs"/bkey,r[1])
    pairs=[compare(*keypair(key))]
    for peer in peers:
        if peer!=key:
            pairs.extend(compare(a,c) for a,c in zip(keypair(key),keypair(peer)))
    return dict(eligible=all(x["eligible"] for x in pairs),checks=pairs,
                scope="Paired diagnostic, includes slower controls. Timings alone never grant qualification.")

def bank_state(p):
    return twin.signature({str(i):v for i,v in enumerate([p.bank.step,*p.bank.p,*p.bank.m,*p.bank.v])})


def probe(root,folder,j):
    """Freeze both sides of the first learning update. Simulator traces never enter the timed legs."""
    import torch as t
    t.set_num_threads(1)
    replaying=j["kind"]=="replay"
    with plant_version("4.0.0" if j.get("version")=="40" else "4.2.0"):
        p=b.make(root,folder/"input",dict(arm="stock"),IDS,route="stock",table=None)
    before=bank_state(p)
    frames=[]
    step=p.sim.step
    def logged(a,bias,down):
        incoming=twin.signature(dict(**p.sim.carry(),action=a,bias=bias,down=down))
        step(a,bias,down)
        frames.append(dict(input=incoming,control=twin.signature(dict(u=p.sim.u)),
                           **{k:twin.signature({k:getattr(p.sim,k)}) for k in ("q","v","warm","trace","xy","pos","over")}))
    with patch.object(p.sim,"step",logged):
        batch=p.rollout()
    check(len(frames)==32 and not bool(p.hard),"first rollout")
    rng=[x.get_state() for x in p.gen]
    rng_digest=twin.signature(dict(enumerate(rng)))
    meta=[twin.signature({i:x}) for i,x in enumerate(batch)]
    if replaying:
        old,new=[read(root/f"receipts/probe-stack{v}.json") for v in (40,42)]
        check(before==old["initial"]==new["initial"] and rng_digest==old["rng"]==new["rng"]
              and frames[0]["input"]==old["frames"][0]["input"]==new["frames"][0]["input"],
              "same beginning and exogenous inputs")
        f=root/"runs/probe-stack40/batch.pt"
        check(sha(f)==old["batch_sha256"],"batch identity")
        batch=t.load(f,map_location=p.device,weights_only=True)
        check([twin.signature({i:x}) for i,x in enumerate(batch)]==old["tensors"],"fixed PPO tensors")
    elif j["version"]=="40":
        t.save([x.cpu() for x in batch],folder/"batch.pt")
    result=p.learn(batch)
    check(all(bool(t.isfinite(x).all()) for x in result) and bool((p.bank.step==32).all()),"optimizer")
    after=bank_state(p)
    if replaying:
        first=next((dict(tick=i,fields=[k for k in x if x[k]!=y[k]])
                    for i,(x,y) in enumerate(zip(old["frames"],new["frames"])) if x!=y),None)
        return dict(eligible=frames==new["frames"] and meta==new["tensors"],first=first,
                    different_PPO_inputs=[i for i,x in enumerate(meta) if x!=old["tensors"][i]],
                    same_closed_update=old["post"]==new["post"],same_replayed_update=after==old["post"],
                    post=after,scope="One update. Input-controlled diagnostic only.")
    return dict(eligible=True,frames=frames,initial=before,post=after,tensors=meta,rng=rng_digest,
                batch_sha256=sha(folder/"batch.pt") if j["version"]=="40" else None)


def quality(ref,r):
    # Unqualified comparisons retain the reasons but never get a speed ratio.
    tests=dict(strict=100*(r["strict"]-ref["strict"])>=-2*24*960,falls=r["fall"]<=ref["fall"],
               count=r["n"]>=ref["n"],safe=r["joint_limit"]==r["nonfinite"]==0,
               target=all(v["t6"] is not None for v in (r,ref)))
    return dict(checks=tests,failed=[k for k,v in tests.items() if not v],formal_speedup=None)


def aggregate(root,j):
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    rows={k:read(root/f"receipts/{k}.json") for k,s in states.items() if s in ("done","negative")}
    h=sha(root/"plan.json")
    check(all(x["plan"]==h and x["id"]==k for k,x in rows.items()),"batch binding")
    pilot={k:{f:x[f] for f in ("inside_s","train_s","phases","warnings","high","work","replays")}
           for k,x in rows.items() if x["job"]["kind"]=="pilot"}
    original=read(ROOT/"data/review28/delivery.json")["cases"]
    refs={k:dict(n=z["n"],t6=z["t6"],**z["control"]) for k,z in original.items()}
    reports={}
    for key in LONG[root.name]:
        end=rows.get(key+"-report")
        if not end:
            continue
        r={k:end[k] for k in ("n","retained","history","train_s","judge_s","wall_s","t6","rate","pilot_first","confirmations")}
        for field in ("strict","fall","joint_limit","nonfinite","warnings"):
            r[field]=sum(z[field] for z in end["final"].values())
        r["by_id"]={s:[v["strict"],v["fall"]] for s,v in end["final"].items()}
        reports[key]=r
    aligned={}
    for k,x in reports.items():
        x["quality"]={ref:quality(v,x) for ref,v in {**refs,**reports}.items() if ref!=k}
        for other in reports:
            if other>=k or SETS[root.name][k][:2]!=SETS[root.name][other][:2]:
                continue
            aligned[k+"-vs-"+other]=b.compare(root/"runs"/k,rows[k],root/"runs"/other,rows[other])
    if root.name=="layout28" and "price-dynamic" in reports:
        prior=root.parent/"full27"
        rec=read(prior/"receipts/priced.json")
        check(rec["plan"]==sha(prior/"plan.json")==read(ROOT/"data/review27/full27.json")["plan"],"previous job")
        aligned["reproduction"]=b.compare(root/"runs/price-dynamic",rows["price-dynamic"],prior/"runs/priced",rec)
    complete=all(k in reports for k in LONG[root.name]) and all(v=="done" for v in states.values())
    return dict(eligible=complete and all(r["eligible"] for r in aligned.values()),states=states,
                pilot=pilot,measured=reports,layout=aligned,formal_speedup=None,
                scope="Development only. Eligibility denotes completeness and repeatability, not quality. No frozen B2.")


def measure(root,folder,job):
    kind=job["kind"]
    if kind=="source":
        z=full.import_ready(root,folder)
        check(z["eligible"] and z["admission"] and z["route"]=="seven-small","binding")
        return z
    if kind in ("replay","probe"):
        return probe(root,folder,job)
    if kind=="guard":
        with twin.profiles():
            return replay.verify(root,folder,job)
    if kind in ("train","pilot"):
        return execute(root,folder,job)
    if kind=="gate":
        return gate(root,job)
    if kind=="judge":
        return full.judge(root,folder,job)
    if kind=="outcome":
        return full.report(root,job)
    check(kind=="summary","unknown job")
    result=aggregate(root,job)
    write(folder/"comparison.json",result)
    return result
