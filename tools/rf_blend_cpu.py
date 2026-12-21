"""Paired parent interventions with a model freeze before the first held-out rollout."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import order21 as plan
from tools import rf_blend_parents as parent,rf_impact_cpu as prev
from tools.rf_world_state import check,load,save,digest


def design(root):
    p=root/"parents"
    d=load(p/"design.json")
    check(d==parent.design(root) and set(load(p/"collect.json")["records"])==
          {parent.key(s,512,4) for s in plan.SEEDS},"state bank")
    pins=tuple(sorted(set((*d["inputs"],"tools/rf_blend_cpu.py","tools/rf_blend_branch.py",
        "tools/rf_impact_cpu.py","tools/rf_impact_branch.py","tools/rf_quality_behavior.py",
        "robofidelity/order21.py","robofidelity/behavior.py","robofidelity/six.py"))))
    return dict(schema="rf.blend.cpu.1",pins={f:digest(ROOT/f) for f in pins},
            bank=digest(p/"design.json"),parents=digest(p/"collect.json"),workers=12,deadline=None,
            model=digest(root.parent/"accel20/results/model.json"),tasks=plan.cases(),
            development=list(plan.DEV),holdout=list(plan.HOLD),orders=list(plan.ORDERS),
            scope="512-update high policy, new panel 4. Four permutations. Age 512+8 and 512+32 "
                  "on CPU panel. Same private 16-world quotas except the first marginal dose. "
                  "Evaluation and seed split are independent of the order-model fit. No GPU E12 claims.")


def verify(root,name,cfg):
    import numpy as np
    spec=cfg["tasks"][name]
    path=root/"cpu"/(name+".json")
    a=load(path)
    check(a["spec"]==spec and a["adapter"]==cfg["pins"]["tools/rf_blend_branch.py"] and
          a["source"]==cfg["pins"]["tools/rf_impact_branch.py"] and a["model"]==cfg["model"]
          and a["checkpoint"]==digest(path.with_suffix(".pt")),"receipt")
    s=spec["seed"]
    check(a["parent"]==load(root/"parents/collect.json")["records"][parent.key(s,512,4)],"parent receipt")
    check(a["learned"]==(digest(root/"results/order-model.json") if s in plan.HOLD else None),"split")
    check(len(a["rows"])==32 and a["signals"]["adam_steps"]==513*32,"optimizer")
    for i,r in enumerate(a["rows"]):
        prev.quota(r)
        check(r["counts"]==[3 if spec["arm"]=="minus" and i==j==0 else 4 for j in range(32)]
              and r["iteration"]==i+1,"branch budget")
    for k,n in ((8,18),(32,36)):
        panel=a["tests"][str(k)]
        check(panel["total"]==n and panel["denominator"]==5*n//6 and panel["success"]==sum(map(all,panel["flags"]))
              and panel["fall"]==sum(v&1 for v in panel["reason"])
              and panel["limit"]==sum(bool(v&2) for v in panel["reason"]),"control")
    check(np.isfinite(a["first"]["x"]).all(),"inputs")
    return a


def reduce_seed(root,s,cfg):
    arms=plan.arms(s)
    out={k:[] for k in arms}
    names={}
    origin=None
    examples={}
    accepted={}
    changes={}
    mask0=None
    for order in plan.ORDERS:
        rows={m:verify(root,plan.name(s,order,m),cfg) for m in arms}
        ref=rows["random"]
        initial=[ref[k] for k in ("first","weights","state","parent")]
        if origin is None:origin=initial
        check(initial==origin,"future permutation leak")
        positions=ref["first"]["draw"]
        anchor=set(positions[:3])
        assigned={}
        for m,a in rows.items():
            name=plan.name(s,order,m)
            names[name]=digest(root/"cpu"/(name+".json"))
            check([a[k] for k in ("first","weights","state","parent")]==initial,"starting identity")
            swaps=0
            for i,(r,b) in enumerate(zip(a["rows"],ref["rows"],strict=True)):
                check(r["noise"]==b["noise"] and r["permutation"]==b["permutation"],"stream")
                masks,other=prev.quota(r),prev.quota(b)
                swaps+=sum((v^z).bit_count() for v,z in zip(masks,other,strict=True))
                if m not in ("stable32","net32"):
                    if i==0:
                        served={j for j in range(16) if masks[0]&(1<<(15-j))}
                        check(anchor<=served and masks[1:]==other[1:],"dose")
                        if m=="minus":check(served==anchor,"minus")
                        else:
                            check(len(served-anchor)==1,"extra")
                            assigned[m]=next(iter(served-anchor))
                    else:check(masks==other,"continuation")
            for k in ("8","32"):
                check(a["tests"][k]["ids"]==ref["tests"][k]["ids"],"evaluation")
            y=a["tests"]["32"]
            out[m].append([y["success"],y["fall"],y["limit"]])
            accepted.setdefault(m,[]).append(a["accepted"])
            changes.setdefault(m,[]).append(swaps)
        check(assigned["random"]==positions[3],"random action")
        if mask0 is None:mask0=assigned
        check(assigned==mask0,"order-dependent first decision")
        for idx in set(assigned.values()):
            keys=[m for m,j in assigned.items() if j==idx]
            check(all(rows[m]["tests"]["32"]["trace"]==rows[keys[0]]["tests"]["32"]["trace"]
                      and rows[m]["rows"][-1]["weights"]==rows[keys[0]]["rows"][-1]["weights"]
                      for m in keys),"duplicate policy")
            a,b=out[keys[0]][-1],out["minus"][-1]
            examples.setdefault(idx,dict(seed=s,world=idx,x=ref["first"]["x"][idx],delta=[]))["delta"].append(
                [a[0]-b[0],a[1]-b[1]])
    return dict(seed=s,arms=out,assigned=mask0,accepted=accepted,bit_diff=changes,
                examples=list(examples.values()),receipts=names,origin=origin[-1])


def bind(path,data):
    if not path.exists():save(path,data)
    check(load(path)==data,"record drift "+path.name)


def run(root):
    cfg=design(root)
    bind(root/"cpu-plan.json",cfg)
    print("registered",digest(root/"cpu-plan.json"),len(cfg["tasks"]),flush=True)
    first=plan.name(plan.DEV[0],plan.ORDERS[0],"minus")
    def work(name):
        if name==first:
            rc=root/"logs/single.rc"
            while not rc.exists() or not rc.stat().st_size:time.sleep(4)
            check(rc.read_text().strip()=="0","first worker")
        if not (root/"cpu"/(name+".json")).exists():
            with (root/"logs"/(name+".txt")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_blend_branch.py"),str(root),name],
                               check=True,stdout=out,stderr=subprocess.STDOUT)
        verify(root,name,cfg)
        print("verified",name,flush=True)

    def phase(seeds):
        rows=[]
        # Limit in-flight work while keeping the worker pool fed across parents.
        with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
            for i in range(0,len(seeds),3):
                active=seeds[i:i+3]
                future={s:[pool.submit(work,plan.name(s,o,m)) for o in plan.ORDERS for m in plan.arms(s)] for s in active}
                for s in active:
                    for job in future[s]:job.result()
                    data=reduce_seed(root,s,cfg)
                    bind(root/"cpu"/f"seed-{s}.json",data)
                    rows.append(data)
                    print("checked parent",s,len(rows),flush=True)
        return rows
    dev=phase(plan.DEV)
    model=plan.fit([r for d in dev for r in d["examples"]])
    bind(root/"results/order-model.json",model)
    print("frozen",digest(root/"results/order-model.json"),flush=True)
    test=phase(plan.HOLD)
    check(cfg==design(root),"final registration")
    bind(root/"results/effects.json",dict(plan=digest(root/"cpu-plan.json"),
            model=digest(root/"results/order-model.json"),outcomes=plan.stats(test),
            subjects={str(s):digest(root/"cpu"/f"seed-{s}.json") for s in plan.SEEDS},
            scope=cfg["scope"]))
    print("complete",len(cfg["tasks"]),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    root=Path(sys.argv[1])
    with (root/"logs/cpu.lock").open("a") as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
