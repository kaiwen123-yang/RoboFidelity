"""Restore 24 archived high policies and create a disjoint, matched CPU state bank."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import inspect
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_world_state as st
from tools.rf_world_state import check,load,save,digest,key

SEEDS=tuple(range(941001,941025))
PANEL=4
AGE=512
START=224


def cohort(seed):
    check(seed in SEEDS,"archived identity")
    return "c%02d-high"%((seed-SEEDS[0])//8+1)


def path(root,seed):
    return root.parent/"behave18/run"/cohort(seed)/str(seed)/"update-000512.pt"


def design(root):
    pins={}
    records={}
    for s in SEEDS:
        ref=root.parent/"behave18/records"/(cohort(s)+".json")
        r=load(ref)
        info=r["learners"][str(s)]["checkpoints"]["512"]
        check(r["method"]=="high" and s in r["seeds"] and digest(path(root,s))==info["checkpoint"],"checkpoint")
        pins[str(s)]={"512":info}
        records[cohort(s)]=digest(ref)
    files=("tools/rf_blend_parents.py","tools/rf_world_state.py","tools/rf_world_ppo.py",
           "studies/adaptive/collect.py","tools/rf_world_paths.py","tools/rf_quality_branch.py")
    return dict(schema="rf.blend.parents.1",checkpoints=pins,records=records,
         inputs={k:digest(ROOT/k) for k in files},panel=PANEL,start=START,age=AGE,deadline=None,
         scope="All three completed high cohorts in original order. Panel 4. No filtering on control outcomes.")


def networks(root,seed,u):
    check(u==AGE,"age")
    return _load(root,seed,u)


def resolve():
    src=inspect.getsource(st.networks)
    anchor='root.parent/"six"/"full/high"/str(seed)/f"update-{u:06d}.pt"'
    check(src.count(anchor)==1,"network path adapter")
    ns=dict(vars(st),external=path)
    exec(compile(src.replace(anchor,"external(root.parent,seed)"),"<parent-path>","exec"),ns)
    return ns["networks"]


def bind():
    global _load
    st.bind()
    _load=resolve()


def one(root,s):
    bind()
    with patch.object(st,"networks",networks),st.t.no_grad():
        st.collect(root/"parents",s,AGE,PANEL,False)


def run(root):
    dest=root/"parents"
    for d in ("raw","receipts"):(dest/d).mkdir(parents=True,exist_ok=True)
    cfg=design(root)
    if not (dest/"design.json").exists():save(dest/"design.json",cfg)
    check(load(dest/"design.json")==cfg,"design")
    def work(s):
        name=key(s,AGE,PANEL)
        rec=dest/"receipts"/(name+".json")
        if not rec.exists():
            with (root/"logs"/("parent-"+str(s)+".txt")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),str(s)],check=True,stdout=out,
                               stderr=subprocess.STDOUT)
        r=load(rec)
        check(r["design"]==digest(dest/"design.json") and r["checkpoint"]==cfg["checkpoints"][str(s)]["512"]
              and r["file"]==digest(dest/"raw"/(name+".npz")) and not r["warnings"] and
              r["parent_repeats"]==320 and not r["trial"],"parent verification")
        print("verified",s,r["elapsed_s"],r["resets"],flush=True)
        return name,digest(rec)
    with ThreadPoolExecutor(max_workers=12) as pool:
        records=dict(pool.map(work,SEEDS))
    save(dest/"collect.json",dict(records=records,design=digest(dest/"design.json")))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    root=Path(sys.argv[1])
    if len(sys.argv)==3:one(root,int(sys.argv[2]))
    else:
        with (root/"logs/parents.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
