"""Independent late replication: advance the original 448 optimizer to 512 with 16 worlds."""
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
from types import SimpleNamespace,FunctionType
import argparse
import inspect
import os
import sys
import time
import subprocess
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,load,save,digest

BUDGET=64
PANEL=3


def adapt(worker):
    # The earlier branch engine and evaluation scripts remain pinned and read-only.
    change=inspect.getsource(worker.behavior.matrix)
    old='(("now",3),("lag30",11),("straight",27))'
    check(change.count(old)==1,"panel adapter")
    scope=dict(vars(worker.behavior))
    exec(compile(change.replace(old,'(("now",7),("lag30",15),("straight",31))'),"<replication-panel>","exec"),scope)
    evaluate=FunctionType(worker.behavior.evaluate.__wrapped__.__code__,scope,argdefs=(False,))
    measure=SimpleNamespace(evaluate=worker.t.no_grad()(evaluate),__file__=__file__)
    source=inspect.getsource(worker.Branch)+"\n"+inspect.getsource(worker.branch)
    rules=[("13000000+","41000000+"),("31310000+","61000000+"),("718217+it","981277+it"),
           ("(16,32)","(32,64)"),("subset=it+1!=32","subset=it+1!=64")]
    for before,after in rules:
        check(source.count(before)==1,before)
        source=source.replace(before,after)
    scope=dict(vars(worker),PANEL=PANEL,BUDGET=BUDGET,behavior=measure,__file__=__file__,
               FAST=(*worker.FAST,"initial"))
    exec(compile(source,"<replication-branch>","exec"),scope)
    return scope["branch"]


def cases(worker):
    return [v for v in worker.cases() if v[1]==448]


def run(root,program,prior):
    todo=cases(program)
    check(len(todo)==104 and not (root/"train.json").exists(),"replication")
    order=("initial","reserve","high","matched","event","td","physics","blend","guard","random","action",
           "value","boundary","low")
    todo.sort(key=lambda x:(order.index(x[-1]),x[0],x[2]))
    def launch(case):
        label=program.name(*case)
        output=root/"train"/(label+".json")
        if not output.is_file():
            with (root/"logs"/(label+".log")).open("xb") as f:
                subprocess.run([sys.executable,"-u","-B",__file__,str(root),"--case",*map(str,case)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        r=load(output)
        check(r["status"]=="finished" and r["source"]==digest(__file__),"branch result")
        if case[-1]!="initial":
            check(len(r["training"])==BUDGET and set(r["panels"])=={"32","64"} and
                  digest(output.with_suffix(".pt"))==r["checkpoint"],"steps")
        return digest(output)
    start=time.time();progress=[];results={};failed=[];active={}
    with ThreadPoolExecutor(max_workers=21) as pool:
        while todo or active:
            remaining=208-len(list((prior/"train").glob("*.json")))
            cap=max(2,21-min(19,max(0,remaining)))
            if not progress or progress[-1][1]!=cap:progress.append([time.time(),cap])
            for v in list(todo):
                if len(active)>=cap:break
                if v[-1]=="matched":
                    src=program.name(*v[:-1],"reserve")
                    if src in failed:
                        failed.append(program.name(*v));todo.remove(v);continue
                    if src not in results:continue
                active[pool.submit(launch,v)]=program.name(*v)
                todo.remove(v)
            if not active:
                check(not todo,"unmet dependency")
                break
            finished,_=wait(active,timeout=5,return_when=FIRST_COMPLETED)
            for f in finished:
                label=active.pop(f)
                try:
                    results[label]=f.result()
                    print("verified",len(results),label,cap,time.time(),flush=True)
                except Exception:
                    failed.append(label);traceback.print_exc()
                    if len(failed)>=2 and not results:raise
    save(root/"train.json",dict(start=start,end=time.time(),source=digest(__file__),workers=progress,
            design=digest(root/"design.json"),model=digest(root/"models/quality.json"),
            original=digest(program.__file__),behavior=digest(program.behavior.__file__),
            records=results,failed=failed))
    check(not failed and len(results)==104,"replication incomplete")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("--case",nargs=4)
    a=cli.parse_args()
    check(__debug__ and os.environ["CODEX_HOOK"]=="0" and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","CPU")
    from tools import rf_quality_branch as engine
    prior=a.root.parent/"quality18"
    for f in ("design.json","models/quality.json"):
        check(digest(prior/f)==digest(a.root/f),"same frozen model")
    if a.case:
        s,u,k,m=a.case
        check((int(s),int(u),k,m) in cases(engine),"late seed")
        adapt(engine)(a.root,int(s),int(u),k,m)
    else:
        run(a.root,engine,prior)
