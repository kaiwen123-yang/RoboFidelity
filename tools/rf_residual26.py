"""Are rare caps genuine numerical failures? Instrument exact-stop, residual and tolerance controls."""
from __future__ import annotations
import hashlib
import statistics
import subprocess
import time
from unittest.mock import patch

from tools.rf_pool import check,read,sha
from tools import rf_bridge26 as joint,rf_graph26
from robofidelity import checked26,residual26

ORIGINAL="d79ff7fef2a8ec2ec118b25517232253b96b09fd69a7564a1192872aa4f6198e"


def jobs(root):
    prior=root.parent/"bridge26"
    check(sha(prior/"plan.json")==ORIGINAL==read(prior/"lanes-complete.json")["plan"],"prior")
    original=read(prior/"plan.json")["jobs"]
    out={"compile":dict(kind="build",arch="sm_120",cpu=True)}
    for code in (4,10):
        out[f"guard-{code}"]=dict(original[f"guard-{code}"],setting="strict")
    arms=[(d,k) for d in (4,10) for k in residual26.CASES]
    for b in (1,2):
        for code,setting in (arms if b==1 else reversed(arms)):
            key=f"r{b}-event-{code}"
            opts=residual26.CASES[setting]
            out[f"b{b}-{code}-{setting}"]=dict(original[key],steps=6,setting=setting,prior=key,
                        numerical=list(opts),needs=[f"guard-{code}"])
    return out


def compile_unit(folder,arch):
    files=residual26.generate()
    for k,v in files.items():
        (folder/k).write_text(v,encoding="utf8")
    cmd=["nvcc","-std=c++17","-O3","-arch="+arch,"--fmad=false","--shared",
         "-Xcompiler=-fPIC","--cudart=shared","-Xptxas=-v","guard26.cu","-o","guarded.so"]
    with (folder/"compiler.txt").open("xb") as log:
        subprocess.run(cmd,cwd=folder,stdout=log,stderr=log,check=True)
    return dict(eligible=True,binary=sha(folder/"guarded.so"),args=cmd,
                generation={k:sha(folder/k) for k in files},build=sha(folder/"compiler.txt"))


def probe(root,folder,job):
    import torch as t
    t.set_num_threads(1)
    check(list(residual26.CASES[job["setting"]])==job["numerical"],"option pin")
    prior=read(root.parent/"bridge26/receipts"/(job["prior"]+".json"))
    check(prior["plan"]==ORIGINAL and prior["job"]["seeds"]==job["seeds"],"input cohort")
    started=time.perf_counter()
    p=joint.make(root,folder/"go2",job)
    init=p.sync()-started
    rows=[]
    caps=[]
    for _ in range(job["steps"]):
        row=rf_graph26.update(p,range(p.s))
        z=p.sim.audit()
        caps.append(p.sim.solver.summary())
        for i,seed in enumerate(job["seeds"]):
            row["identities"][str(seed)].update(precision=z["request"][i],general=z["flags"][i])
        row["cost"]=z
        rows.append(row)
        print(job["setting"],len(rows),z["general"],caps[-1]["world_actions"],caps[-1]["nonzero"],flush=True)
    elapsed=p.sync()-started
    cmp=rf_graph26.mismatch(prior["trace"][:job["steps"]],rows)
    ok=job["setting"]!="strict" or not cmp["first"]
    return dict(eligible=ok,prior_diff=cmp,init_s=init,inside_s=elapsed,
                phases={k:sum(z[k] for z in rows) for k in ("rollout_s","learn_s","audit_s")},
                fallback=sum(z["cost"]["general"] for z in rows),touches=sum(x["world_actions"] for x in caps),
                positives=sum(x["nonzero"] for x in caps),warnings=sum(z["flags"] for z in rows),
                trace=rows,caps=caps,scope="Six diagnostic updates. Only strict compares execution equivalence. Other methods require quality checks.")


def measure(root,folder,job):
    if job["kind"]=="build":
        return compile_unit(folder,job["arch"])
    with patch.object(checked26,"Solver",lambda lib,source,n:residual26.Extended(lib,source,n,job["setting"])):
        if job["kind"]=="guard":
            return joint.audit(root,folder,job)
        return probe(root,folder,job)
