"""Bounded work, not bounded time. Verify and publish complete intervention groups."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import impact21 as plan
from tools.rf_world_state import check,digest,load,save

PINS=("robofidelity/impact21.py","tools/rf_impact_branch.py","tools/rf_impact_cpu.py",
      "tools/rf_quality_branch.py","tools/rf_world_state.py","tools/rf_world_ppo.py",
      "tools/rf_world_paths.py","tools/rf_quality_behavior.py","robofidelity/behavior.py",
      "robofidelity/six.py","studies/adaptive/collect.py")


def design(root):
    files=["gain18/design.json","gain18/collect.json","accel20/results/model.json"]
    for u in plan.PARENTS:
        for s in plan.SEEDS:
            files.extend([f"gain18/receipts/{s}-{u}-2.json",f"six/full/high/{s}/update-{u:06d}.pt"])
    return dict(schema="rf.impact.cpu.1",pins={k:digest(ROOT/k) for k in PINS},
                inputs={f:digest(root.parent/f) for f in files},tasks=plan.cases(),
                groups=[plan.key(*g) for g in plan.groups()],updates=32,workers=12,deadline=None,
                scope="Sixteen CPU worlds, paired starts. Secondary perturbation study, never E12. "
                      "Three common high worlds plus zero or one extra on first action. "
                      "Subsequent draws and PPO permutations matched. Sustained arms replace whole masks.")


def quota(row):
    raw=bytes.fromhex(row["mask"])
    check(len(raw)==64,"bits")
    masks=[int.from_bytes(raw[i:i+2],"big") for i in range(0,64,2)]
    counts=[i.bit_count() for i in masks]
    check(counts==row["counts"] and row["substeps"]==25600+50*sum(counts),"work")
    return masks


def examine(root,name,conf):
    f=root/"cpu"/name
    d=load(f.with_suffix(".json"))
    spec=conf["tasks"][name]
    check(d["spec"]==spec and d["model"]==conf["inputs"]["accel20/results/model.json"]
          and d["source"]==conf["pins"]["tools/rf_impact_branch.py"] and
          d["checkpoint"]==digest(f.with_suffix(".pt")),"source")
    check(len(d["rows"])==32 and d["signals"]["adam_steps"]==32*(spec["parent"]+1),"updates")
    for i,r in enumerate(d["rows"]):
        quota(r)
        check(r["iteration"]==i+1 and r["counts"]==[3 if i==j==0 and spec["arm"]=="minus" else 4
              for j in range(32)],"per action")
    for i,n in ((8,18),(32,36)):
        a=d["tests"][str(i)]
        check(a["denominator"]==5*n//6 and a["total"]==n and a["success"]==sum(map(all,a["flags"]))
              and a["fall"]==sum(v&1 for v in a["reason"])
              and a["limit"]==sum(bool(v&2) for v in a["reason"]),"panel")
    return d


def group(root,g,cfg):
    key=plan.key(*g)
    byarm={m:examine(root,key+"-"+m,cfg) for m in plan.ARMS}
    ref=byarm["random"]
    positions=ref["first"]["draw"]
    allowed=[j for j in range(16) if j not in positions[:3]]
    net=ref["first"]["net"]
    event=ref["first"]["event"]
    chosen=dict(best=max(allowed,key=net.__getitem__),last=min(allowed,key=net.__getitem__),
                random=positions[3],event=max(allowed,key=event.__getitem__))
    results={}
    for arm,v in byarm.items():
        check(all(v[k]==ref[k] for k in ("state","parent","weights","first")),"origin")
        for i,(a,b) in enumerate(zip(v["rows"],ref["rows"],strict=True)):
            check(a["noise"]==b["noise"] and a["permutation"]==b["permutation"],"RNG order")
            mask,baseline=quota(a),quota(b)
            if arm in ("minus",*chosen):
                if not i:
                    expected=positions[:3]+([chosen[arm]] if arm!="minus" else [])
                    check(mask[0]==sum(1<<(15-k) for k in expected) and mask[1:]==baseline[1:],"single dose")
                else:check(mask==baseline,"continuation")
            if arm in ("net4","event4") and i>=4:check(mask==baseline,"four-step continuation")
        tests=[v["tests"][str(k)] for k in plan.POINTS]
        check(all(t["ids"]==ref["tests"][str(k)]["ids"] for t,k in zip(tests,plan.POINTS,strict=True)),"panels")
        results[arm]=dict(passed=[t["success"] for t in tests],falls=[t["fall"] for t in tests],
              limits=[t["limit"] for t in tests],steps=sum(r["substeps"] for r in v["rows"]),
              weights=[v["rows"][i-1]["weights"] for i in (1,8,32)],
              signal=v["signals"]["actor_step_hash"],clips=v["signals"]["clip_after"],
              board=[t["trace"] for t in tests],
              receipt=digest(root/"cpu"/(key+"-"+arm+".json")))
    for m,x in chosen.items():
        if x==chosen["random"]:
            check(all(results[m][k]==results["random"][k] for k in ("weights","board","signal")),"tied choice")
    check(results["net4"]["weights"][0]==results["net32"]["weights"][0],"common intervention")
    return dict(seed=g[0],parent=g[1],order=g[2],source=ref["parent"],chosen=chosen,
                prediction={m:net[i] for m,i in chosen.items()},arms=results)


def run(root):
    conf=design(root)
    dest=root/"cpu-plan.json"
    if not dest.exists():save(dest,conf)
    check(conf==load(dest),"design drift")
    first=plan.key(*plan.groups()[0])+"-minus"
    def work(name):
        f=root/"cpu"/(name+".json")
        if name==first:
            rc=root/"logs/parent.rc"
            import time
            while not rc.exists() or not rc.stat().st_size:time.sleep(5)
            check(rc.read_text().strip()=="0","first branch")
        if not f.exists():
            with (root/"logs"/(name+".txt")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_impact_branch.py"),str(root),name],
                               stdout=out,stderr=subprocess.STDOUT,check=True)
        examine(root,name,conf)
        print("verified",name,flush=True)
    print("registered",digest(dest),len(conf["tasks"]),flush=True)
    rows=[]
    with ThreadPoolExecutor(max_workers=conf["workers"]) as pool:
        # Admit at most two groups at once. A failed group stops further admission.
        groups=plan.groups()
        for i in range(0,len(groups),2):
            batch=groups[i:i+2]
            pending={g:[pool.submit(work,plan.key(*g)+"-"+m) for m in plan.ARMS] for g in batch}
            for g in batch:
                for job in pending[g]:job.result()
                data=group(root,g,conf)
                receipt=root/"cpu"/(plan.key(*g)+".json")
                if not receipt.exists():save(receipt,data)
                check(load(receipt)==data,"evidence")
                rows.append(data)
                print("cohort",len(rows),plan.key(*g),flush=True)
                if len(rows) in (1,4,8,16,24):
                    output=root/"results"/("branches-%02d.json"%len(rows))
                    report=dict(plan=digest(dest),groups=[plan.key(*x) for x in groups[:len(rows)]],
                          results=plan.effect(rows),scope=conf["scope"])
                    if not output.exists():save(output,report)
                    check(load(output)==report,"summary")
    check(design(root)==conf and len(rows)==24,"campaign integrity")


if __name__=="__main__":
    check(os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and __debug__,"CPU")
    root=Path(sys.argv[1])
    with (root/"logs/cpu.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
