"""One real first action, 100 native 0.2 ms steps. No learning or timed credit."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from tools import rf_drift29 as ref
from tools.rf_pool import check,read,sha,write

GROUPS={
    "base24":(24,2,False),
    "solve24":(24,2,True),
    "base8":(8,2,False),
    "solve8":(8,2,True),
    "reduce8":(8,6,False),
    "all8":(8,7,False),
    "sort24":(24,3,False),
    "sortsolve24":(24,3,True),
    "check42":(24,2,False),
}


def design():
    jobs={}
    for i in (1,2):
        for name,(width,bits,solve) in (GROUPS.items() if i==1 else reversed(GROUPS.items())):
            v="42" if name=="check42" else "40"
            jobs[f"{name}-{i}"]=dict(kind="probe",python="py"+v,version=v,group=name,
                                    width=width,bits=bits,solve=solve,replicate=i)
    for name in GROUPS:
        jobs["pair-"+name]=dict(kind="pair",cpu=True,needs=[name+"-1",name+"-2"])
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    ref.dev.full.jobs(root)
    return design()


@contextmanager
def solver_only(enable):
    """Keep contact assembly untouched. Select ordered reductions only while building solve()."""
    if not enable:
        yield
        return
    from mujoco_warp._src import solver
    fn=solver.solve
    def ordered(m,d,*args,**kw):
        old=m.opt.deterministic
        m.opt.deterministic=old|4
        try:
            return fn(m,d,*args,**kw)
        finally:
            m.opt.deterministic=old
    with patch.object(solver,"solve",ordered):
        yield


def probe(root,folder,j):
    import torch as t
    t.set_num_threads(1)
    ids=ref.dev.IDS[:j["width"]]
    # Capture a standard initial pool before selecting the diagnostic solver.
    with ref.flags(j["version"],2):
        p=ref.dev.b.make(root,folder/"initial",dict(arm="stock"),ids,route="stock",table=None)
    s=p.sim
    tab={}
    class Received(Exception):
        pass
    def stop(a,bias,down):
        tab.update(a=a.clone(),bias=bias.clone(),down=down.clone())
        raise Received
    with patch.object(s,"step",stop):
        try:
            p.rollout()
        except Received:
            pass
    check(set(tab)=={"a","bias","down"},"policy action")
    identity=ref.dev.twin.signature(dict(**s.carry(),action=tab["a"],bias=tab["bias"],down=tab["down"]))
    goal=s.neutral+s.scale*tab["a"]
    goal[:,::3]+=tab["bias"][:,None]
    s.u.copy_(goal.clamp(s.lo,s.hi))
    s.wrench[:,s.trunk,2]=-tab["down"]
    s.over.zero_()
    m,d=s.model,s.data
    m.opt.deterministic=j["bits"]
    def view(x):
        return s.wp.to_torch(x)
    check(s.sub==10 and int(m.opt.deterministic)==j["bits"],"input fidelity")
    ctrl=ref.sig(s.u,s.wrench)
    columns=t.arange(d.njmax,device=p.device)
    soft=int(s.mw.OverflowType.ITERATIONS|s.mw.OverflowType.LS_ITERATIONS)
    frames=[]
    with solver_only(j["solve"]):
        for tick in range(100):
            s.mw.step(m,d)
            count=view(d.nefc).reshape(-1)
            mask=columns[None,:]<count[:,None]
            observables=dict(rows=count,free_acc=view(d.qacc_smooth),iterations=view(d.solver_niter),
                constraint_force=view(d.qfrc_constraint),acc=view(d.qacc),q=s.q,v=s.v,warm=s.warm)
            for field in ("Jqvel","aref","force"):
                a=view(getattr(d.efc,field))
                observables[field]=t.where(mask,a,0.)
            check(not bool(((s.over.long()&~soft)!=0).any()) and
                  all(bool(t.isfinite(x).all()) for x in observables.values()),"physics")
            frames.append(dict(tick=tick+1,active=int(count.sum()),peak=int(count.max()),
                           metrics={k:ref.sig(x) for k,x in observables.items()}))
    file=folder/"steps.json"
    write(file,frames)
    return dict(eligible=True,initial=identity,ctrl=ctrl,steps=sha(file),microsteps=len(frames),
                policies=list(ids),simulated_ms=20,scope="Eager physics only. First action from fresh policy.")


def first(a,b):
    check(len(a)==len(b)==100,"complete step pair")
    diffs={}
    for i,(x,y) in enumerate(zip(a,b,strict=True),1):
        check(x["tick"]==y["tick"]==i and x["metrics"].keys()==y["metrics"].keys(),"aligned steps")
        for k,v in x["metrics"].items():
            if y["metrics"][k]!=v:
                diffs.setdefault(k,i)
    return diffs


def pair(root,j):
    keys=j["needs"]
    x,y=[ref.receipt(root,k) for k in keys]
    check(all(x[k]==y[k] for k in ("initial","ctrl","policies","microsteps")),"paired inputs")
    paths=[root/"runs"/k/"steps.json" for k in keys]
    check(all(sha(f)==r["steps"] for f,r in zip(paths,(x,y))),"bound trace")
    a,b=[read(f) for f in paths]
    changes=first(a,b)
    return dict(eligible=True,initial=x["initial"],ctrl=x["ctrl"],first=changes,stable=not changes,
                first_contact_or_constraint=next((r["tick"] for r in a if r["active"]),None))


def measure(root,folder,job):
    if job["kind"]=="probe":
        return probe(root,folder,job)
    if job["kind"]=="pair":
        return pair(root,job)
    states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
    results={}
    for name in GROUPS:
        k="pair-"+name
        if states[k]=="done":
            r=ref.receipt(root,k)
            results[name]={q:r[q] for q in ("initial","ctrl","first","stable","first_contact_or_constraint")}
    for width in (8,24):
        selected=[(v["initial"],v["ctrl"]) for k,v in results.items() if GROUPS[k][0]==width]
        check(len(set(selected))<=1,"cross-method inputs")
    out=dict(eligible=len(results)==len(GROUPS),results=results,states=states,formal_speedup=None)
    write(folder/"comparison.json",out)
    return out
