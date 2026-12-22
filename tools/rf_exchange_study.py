"""Finite CPU-only check, no changes to the eight registered campaigns."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools.rf_world_state import check,load,digest,save
from tools.rf_impact_cpu import quota
from robofidelity import exchange22 as plan

PINS=("tools/rf_exchange_study.py","tools/rf_exchange_branch.py","robofidelity/exchange22.py",
      "tools/rf_impact_branch.py","tools/rf_blend_branch.py","tools/rf_blend_parents.py",
      "tools/rf_quality_branch.py","tools/rf_quality_behavior.py","tools/rf_world_ppo.py",
      "tools/rf_world_state.py","tools/rf_impact_cpu.py","robofidelity/order21.py","robofidelity/behavior.py")


def bind(f,d):
    if not f.exists():save(f,d)
    check(load(f)==d,"changed "+str(f.name))


def design(root):
    old=root.parent/"blend21"
    src=old/"results/order-model.json"
    check(digest(src)==load(old/"results/effects.json")["model"],"development bank")
    return dict(schema="rf.exchange.cpu.1",pins={k:digest(ROOT/k) for k in PINS},model=digest(root/"model.json"),
                old_model=digest(src),parents=digest(old/"parents/collect.json"),
                tasks=plan.cases(),start=plan.START,orders=list(plan.ORDERS),workers=12,deadline=None,
                decision="Require paired success gains without fall increase in all four orders and tail protection "
                         "against both random and matched swaps. No GPU or long-run admission.",
                scope="Transfer study on existing 12 held-out identities from panel 4. Later state 352, "
                      "new streams and orders. CPU control panel only, not a fresh independent cohort.")


def report(root,s,o,cfg):
    prefix=plan.group(s,o)
    data={}
    arms={}
    records={}
    for k in plan.ARMS:
        name=prefix+"-"+k
        file=root/"cpu"/(name+".json")
        a=load(file)
        check(a["spec"]==cfg["tasks"][name] and a["adapter"]==cfg["pins"]["tools/rf_exchange_branch.py"]
              and a["frozen"]==cfg["model"] and a["absolute"]==cfg["old_model"]
              and a["checkpoint"]==digest(file.with_suffix(".pt")),"binding")
        check(len(a["rows"])==32 and len(a["moves"])==1024 and a["signals"]["adam_steps"]==513*32,"clocks")
        for u,n in ((8,18),(32,36)):
            t=a["tests"][str(u)]
            check(t["total"]==n and t["denominator"]==5*n//6 and t["success"]==sum(map(all,t["flags"]))
                  and t["fall"]==sum(v&1 for v in t["reason"]) and t["limit"]==sum(bool(v&2) for v in t["reason"]),
                  "control")
        data[k]=a
        records[k]=digest(file)
        arms[k]=dict(passed=t["success"],falls=t["fall"],limits=t["limit"],offered=a["offered"],
                  changed=sum(a["moves"]),steps=sum(r["substeps"] for r in a["rows"]),
                  seconds=a["seconds"],early=a["tests"]["8"]["success"],
                  first=[a["signals"]["actor_step_hash"],a["signals"]["clip_after"]])
    ref=data["random"]
    for k,a in data.items():
        check(all(a[f]==ref[f] for f in ("weights","parent","state","first")),"initial conditions")
        check(arms[k]["steps"]==1024000 and all(a["tests"][u]["ids"]==ref["tests"][u]["ids"]
              for u in ("8","32")),"budget or controls")
        for i,(x,y) in enumerate(zip(a["rows"],ref["rows"],strict=True)):
            check(x["iteration"]==i+1 and x["noise"]==y["noise"] and x["permutation"]==y["permutation"],"RNG")
            m,n=quota(x),quota(y)
            check(x["counts"]==[4]*32,"per-tick work")
            moves=[(v^w).bit_count()//2 for v,w in zip(m,n,strict=True)]
            check(moves==a["moves"][i*32:i*32+32] and (k=="absolute" or max(moves)<=1),"swap coverage")
            if k=="pulse":
                if i>=4:check(m==n,"pulse suffix")
                else:check(x["weights"]==data["exchange"]["rows"][i]["weights"],"pulse prefix")
        if not arms[k]["changed"]:
            check(a["tests"]["32"]["trace"]==ref["tests"]["32"]["trace"] and
                  a["rows"][-1]["weights"]==ref["rows"][-1]["weights"],"no-op drift")
    check(data["matched"]["moves"]==data["exchange"]["moves"],"matched schedule")
    return dict(seed=s,order=o,key=prefix,arms=arms,receipts=records,origin=ref["parent"],
                state=ref["state"],first=ref["first"]["action"],chosen=ref["first"]["draw"])


def run(root):
    src=root.parent/"blend21/results/order-model.json"
    bind(root/"model.json",plan.fit(load(src)))
    cfg=design(root)
    bind(root/"design.json",cfg)
    print("registered",digest(root/"design.json"),len(cfg["tasks"]),flush=True)
    def work(name):
        f=root/"cpu"/(name+".json")
        if not f.exists():
            with (root/"logs"/(name+".txt")).open("xb") as log:
                subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_exchange_branch.py"),str(root),name],
                               check=True,stdout=log,stderr=subprocess.STDOUT)
        check(load(f)["spec"]==cfg["tasks"][name],"worker")
        print("verified",name,flush=True)
    groups=[]
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        for o in plan.ORDERS:
            # One complete set of all seeds per permutation. Launch matched branches
            # only after the corresponding yes/no sequence has been generated.
            for m in ("exchange","random","absolute","pulse","matched"):
                names=[plan.group(s,o)+"-"+m for s in plan.HOLD]
                for _ in pool.map(work,names):pass
            for s in plan.HOLD:
                row=report(root,s,o,cfg)
                bind(root/"cpu"/(row["key"]+".json"),row)
                groups.append(row)
            print("permutation",o,len(groups),flush=True)
    for s in plan.HOLD:
        check(len({(r["origin"],r["state"],r["first"],tuple(r["chosen"])) for r in groups if r["seed"]==s})==1,
              "order leak")
    check(design(root)==cfg,"source or model drift")
    bind(root/"results/complete.json",dict(plan=digest(root/"design.json"),summary=plan.summary(groups),
              receipts={r["key"]:digest(root/"cpu"/(r["key"]+".json")) for r in groups}))
    print("complete",len(groups),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    root=Path(sys.argv[1])
    with (root/"logs/study.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
