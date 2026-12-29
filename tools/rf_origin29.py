"""Run the three pinned V3 ordering changes independently in the new 4.0 pipeline."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import os
from tools import rf_drift29 as d
from tools.rf_pool import read,write,sha,check

FACTORS=("order","cone","grad")
# Coefficients refer to row order, elliptic contact Hessian, Newton gradient.
CASES=("111","010","001","100","000","110","011","101")


def module_digest(module):
    return sha(Path(module.__file__))


def design():
    p={}
    for i in (1,2):
        for key in CASES if i==1 else CASES[::-1]:
            p[f"probe-{key}-{i}"]=dict(kind="probe",python="py40",mode=key,bits=2,version="40",rep=i)
    for key in CASES:
        p["pair-"+key]=dict(kind="pair",cpu=True,mode=key,needs=[f"probe-{key}-{i}" for i in (1,2)])
    p["report"]=dict(kind="report",cpu=True,after=list(p))
    return p


def jobs(root):
    d.dev.full.jobs(root)
    for src in ("robofidelity/rf_train.py","scripts/p08/v3_order.py","scripts/p08/v3_reduce.py"):
        check(sha(root/"repo"/src)==sha(root.parent/"dense27/repo"/src),"V3 provenance")
    if root.name=="detail29":
        old=root.parent/"origin29"
        check(sha(old/"plan.json")==read(root/"repo/data/review29/origin29.json")["plan"]==
              read(old/"lanes-complete.json")["plan"],"first attempt")
        for k,j in design().items():
            if j["kind"]=="probe":
                check("AttributeError: 'str' object has no attribute 'read_bytes'" in
                      (old/f"logs/{k}.log").read_text(),"old failure")
    return design()


@contextmanager
def corrections(mode):
    from p02x import gpu
    from robofidelity import rf_train as fit
    from mujoco_warp._src import solver,constraint
    base=Path(os.getenv("RF_FIXTURE_ROOT",str(Path(__file__).resolve().parents[1]/"assets/go2")))
    check(mode in CASES,"ordering")
    flags=tuple(c=="1" for c in mode)
    check(fit.SOLVERS["fixed"]==(True,True,True),"original flags")
    with patch.dict(fit.SOLVERS,{"probe":flags}), fit.physics(gpu,base,"probe") as counts:
        yield dict(enabled=flags,calls=counts,solver=module_digest(solver),assembly=module_digest(constraint))


def measure(root,folder,job):
    if job["kind"]=="probe":
        with corrections(job["mode"]) as tags:
            r=d.trace(root,folder,job)
        return dict(**r,hooks=tags)
    if job["kind"]=="pair":
        return d.compare(root,job)
    states={k:read(root/f"state/{k}.json")["state"]for k in job["after"]}
    aligned=set()
    table={}
    for key in CASES:
        if states["pair-"+key]!="done":
            continue
        for i in (1,2):
            a=d.receipt(root,f"probe-{key}-{i}")
            aligned.add((a["initial"],a["frames"][0]["input"],a["frames"][0]["u"],a["rng"]))
        out=d.receipt(root,"pair-"+key)
        table[key]=dict(stable=out["stable"],delta=out["comparisons"][0])
    check(len(aligned)<=1,"same external inputs")
    r=dict(eligible=len(table)==len(CASES),factors=FACTORS,cells=table,states=states,formal_speedup=None)
    write(folder/"comparison.json",r)
    return r
