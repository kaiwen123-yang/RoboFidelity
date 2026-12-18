"""Bounded CPU experiment queue with reserve/matched dependencies and shared control anchors."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import argparse
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,save,load,digest


def execute(root,args,worker,program):
    label=worker.name(*args)
    out=root/"train"/(label+".json")
    if not out.exists():
        check(digest(worker.__file__)==program,"source drift")
        initial=args[-1]=="initial"
        logfile=root/"logs"/(("anchor-" if initial else "train-")+label+".log")
        cmd=[sys.executable,"-B","-u",worker.__file__,str(root),*map(str,args)]
        if initial:
            cmd=[sys.executable,"-B","-u",__file__,str(root),"--anchor",str(args[0]),str(args[1])]
        with logfile.open("xb") as f:
            subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
    r=load(out)
    check(r["source"]==(digest(__file__) if args[-1]=="initial" else program) and r["status"]=="finished" and
          (r["seed"],r["update"],r["axis"],r["method"])==args,"different branch")
    if args[-1]!="initial":
        check(len(r["training"])==32 and r["checkpoint"]==digest(out.with_suffix(".pt")),"incomplete")
    return digest(out)


def anchor(root,s,u):
    from tools import rf_quality_branch as worker
    worker.st.bind()
    stamp=time.time()
    # No training step and no error scorer for the unmodified checkpoint.
    branch=worker.Branch(root,s,u,"H","high")
    measure=worker.behavior.evaluate(branch.nets[0],branch.robot)
    save(root/"train"/(worker.name(s,u,"H","initial")+".json"),dict(
        seed=s,update=u,axis="H",method="initial",status="finished",initial=branch.initial,
        initial_weights=worker.fingerprint(branch.nets),origin=branch.source,training=[],panels={"0":measure},
        source=digest(__file__),evaluation=digest(worker.behavior.__file__),design=digest(root/"design.json"),
        seconds=time.time()-stamp,checkpoint=None))


def run(root):
    from tools import rf_quality_branch as worker
    start=time.time()
    source=digest(worker.__file__)
    trial=load(root/"checks/8445-128-L-reserve.json")
    check(trial["status"]=="trial" and trial["source"]==source and len(trial["training"])==2,
          "preflight not verified")
    todo=worker.cases()
    check(len(todo)==len(set(todo))==208 and not (root/"train.json").exists(),"wrong cohort")
    # Pair different methodologies throughout the sequence; parents and reserve are needed first.
    order=("initial","reserve","high","event","td","matched","blend","guard","random","value",
           "action","physics","boundary","low")
    todo.sort(key=lambda x:(order.index(x[-1]),x[0],x[1],x[2]))
    results={};failed=[];progress=[]
    with ThreadPoolExecutor(max_workers=20) as pool:
        active={}
        while todo or active:
            prior=root.parent/"log/rfq_train.bash"
            live=prior.exists() and not prior.with_suffix(".rc").exists() and (root/"checks/old-dispatch.py").exists()
            cap=20 if (root/"probe.json").exists() else (5 if live else 8)
            if not progress or cap!=progress[-1][1]:
                progress.append([time.time(),cap])
                print("slots",cap,flush=True)
            for args in list(todo):
                if len(active)>=cap:break
                if live and args[-1]=="reserve" and (root/"logs"/("train-"+worker.name(*args)+".log")).exists():
                    continue
                if args[-1]=="matched":
                    src=worker.name(*args[:-1],"reserve")
                    if src in failed:
                        todo.remove(args);failed.append(worker.name(*args))
                        continue
                    if src not in results:continue
                active[pool.submit(execute,root,args,worker,source)]=worker.name(*args)
                todo.remove(args)
            if not active:
                check(not todo,"unresolved dependency")
                break
            complete,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for f in complete:
                label=active.pop(f)
                try:
                    results[label]=f.result()
                    print("verified",len(results),label,time.time(),flush=True)
                except Exception:
                    traceback.print_exc()
                    failed.append(label)
                    if len(failed)>=4 and not results:raise RuntimeError("startup failures")
    save(root/"train.json",dict(workers=progress,records=results,failed=failed,start=start,end=time.time(),
             source=digest(__file__),branch=source,design=digest(root/"design.json")))
    check(not failed and len(results)==208,"unresolved branch")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("--anchor",type=int,nargs=2)
    args=a.parse_args()
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","cpu")
    if args.anchor:anchor(args.root,*args.anchor)
    else:run(args.root)
