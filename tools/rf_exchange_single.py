"""Fill exactly the missing first-action counterfactuals for the frozen predictor."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,digest,save,check
from robofidelity import exchange22 as e
from tools.rf_impact_cpu import quota

SUPPORT="394f7b5346e0dfc2a5572813daf98e352b19faac525ced631305e671c3315d7e"


def design(root):
    p=root/"results/support.json"
    check(digest(p)==SUPPORT and load(p)["frozen"]==digest(root/"model.json"),"frozen proposal")
    missing=[r for r in load(p)["rows"] if r["outcome"] is None]
    check([(r["seed"],r["proposal"]) for r in missing]==[(941002,8),(941012,1)],"no extra arms")
    jobs={f"m{r['seed']}-{o}":dict(seed=r["seed"],parent=512,arm="exchange_once",order=o,
          replace=r["baseline"],admit=r["proposal"]) for r in missing for o in e.prior.ORDERS}
    return dict(source=digest(__file__),support=SUPPORT,model=digest(root/"model.json"),tasks=jobs,
                start=224,workers=4,deadline=None,only_change="first tick fourth seat",
                scope="Historical missing arms only. No fitting or threshold changes. No GPU or E12.")


def branch(root,name):
    from tools import rf_blend_branch as b
    b.bank.bind()
    tasks=load(root/"single-plan.json")["tasks"]
    cfg=tasks[name]
    t=b.t
    class Once(b.Fork):
        def __init__(self,path,spec):
            super().__init__(root.parent/"blend21",spec)
            self.arm="random"
        def choose(self,j,cmd,obs,mu,raw,rnd,bank,history,it):
            m=super().choose(j,cmd,obs,mu,raw,rnd,bank,history,it)
            if j==it==0:
                x=t.tensor(self.first_input["x"],dtype=t.float32)
                draw=t.tensor(self.first_input["draw"])
                selected,_,_=e.replace_slot(x,draw,e.prepare(load(root/"model.json"),t,"cpu"))
                check(int(draw[3])==cfg["replace"] and int(selected)==cfg["admit"] and
                      not m[selected] and m[draw[3]],"prediction drift")
                m[draw[3]]=False
                m[selected]=True
            return m
    conf=SimpleNamespace(cases=lambda:tasks,POINTS=e.POINTS,N=e.N)
    with patch.object(b.prior.Branch,"__init__",b.initializer()),patch.object(b.prior.st,"networks",b.bank.networks), \
         patch.object(b.original,"Fork",Once),patch.object(b.original,"plan",conf):
        b.original.train(root,name)


def examine(root,cfg):
    table=load(root/"results/support.json")["rows"]
    refs={}
    hashes={}
    for r in table:
        if r["outcome"] is not None:continue
        s=r["seed"]
        old=root.parent/"blend21/cpu"
        base=old/f"seed-{s}.json"
        check(digest(base)==r["receipt"],"parent")
        r["outcome"]=[]
        for o in e.prior.ORDERS:
            name=f"m{s}-{o}"
            key=e.prior.name(s,o,"random")
            source=old/(key+".json")
            check(digest(source)==load(base)["receipts"][key],"old evidence")
            ref=load(source)
            file=root/"cpu"/(name+".json")
            data=load(file)
            check(data["checkpoint"]==digest(file.with_suffix(".pt")) and data["spec"]==cfg["tasks"][name],
                  "new evidence")
            check(all(data[k]==ref[k] for k in ("model","source","first","weights","parent","state")),
                  "initial conditions")
            check(len(data["rows"])==32 and data["signals"]["adam_steps"]==513*32,"updates")
            for i,(a,b) in enumerate(zip(data["rows"],ref["rows"],strict=True)):
                check(a["noise"]==b["noise"] and a["permutation"]==b["permutation"] and
                      a["counts"]==b["counts"]==[4]*32,"matched random streams")
                x,y=quota(a),quota(b)
                if i==0:
                    y[0]^=(1<<(15-r["baseline"]))|(1<<(15-r["proposal"]))
                check(x==y,"changes outside intervention")
            for u in ("8","32"):
                a,b=data["tests"][u],ref["tests"][u]
                check(a["ids"]==b["ids"] and a["success"]==sum(map(all,a["flags"])) and
                      a["fall"]==sum(k&1 for k in a["reason"]),"panel")
            r["outcome"].append([a["success"]-b["success"],a["fall"]-b["fall"]])
            refs[name]=dict(baseline=digest(source),limits=a["limit"],control_limits=b["limit"])
            hashes[name]=digest(file)
    changed=[r for r in table if r["proposal"]!=r["baseline"]]
    def summary(rows):
        tails=[e.prior.label(r["outcome"]) for r in rows]
        return dict(seeds=len(rows),means=list(map(mean,zip(*tails))),orders=[
               list(map(mean,zip(*(r["outcome"][i] for r in rows)))) for i in range(4)],
               unanimous=sum(all(x>0 and y<=0 for x,y in r["outcome"]) for r in rows),
               tail_pair=sum(x[1]>0 and x[3]<=0 for x in tails))
    return dict(registration=digest(root/"single-plan.json"),hashes=hashes,controls=refs,all=summary(table),
                changed=summary(changed),outcomes={str(r["seed"]):r["outcome"] for r in changed})


def run(root):
    cfg=design(root)
    dest=root/"single-plan.json"
    if not dest.exists():save(dest,cfg)
    check(load(dest)==cfg,"registration changed")
    print("registered",digest(dest),flush=True)
    def work(n):
        if not (root/"cpu"/(n+".json")).exists():
            with (root/"logs"/(n+".txt")).open("xb") as f:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),n],stdout=f,
                               stderr=subprocess.STDOUT,check=True)
        print("branch",n,flush=True)
    with ThreadPoolExecutor(max_workers=cfg["workers"]) as pool:
        list(pool.map(work,cfg["tasks"]))
    check(cfg==design(root),"code or input drift")
    result=examine(root,cfg)
    save(root/"results/single.json",result)
    print("verified",result["changed"])


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU")
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        check(design(root)==load(root/"single-plan.json"),"pinned inputs")
        branch(root,sys.argv[2])
    else:run(root)
