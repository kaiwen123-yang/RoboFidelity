"""Bounded CPU jobs downstream of state capture. Consume only verified, atomic receipts."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from rf_world_state import ROOT,check,save,load,key,digest,SEEDS,DEV,TEST,UPDATES


def dispatch(root,kind,workers):
    if kind=="swaps":
        script="rf_world_ppo.py"
        jobs=[(s,u,p) for p in (0,1) for u in (64,512,256,384) for seeds in (DEV,TEST) for s in seeds]
        dep="receipts"
    else:
        script="rf_world_rank.py" if kind=="results" else "rf_world_paths.py"
        jobs=[(s,u,p) for p in (0,1) for u in (64,512,256,384) for s in TEST]
        dep="swaps"
    src=ROOT/"tools"/script
    source=digest(src)
    out=root/kind
    out.mkdir(exist_ok=True)
    def run(job):
        name=key(*job)
        receipt=out/(name+".json")
        if not receipt.exists():
            check(digest(src)==source,"code changed")
            with (root/"logs"/(kind+"-"+name+".txt")).open("xb") as f:
                subprocess.run([sys.executable,"-B","-u",str(src),str(root),*map(str,job)],check=True,
                               stdout=f,stderr=subprocess.STDOUT)
        record=load(receipt)
        check(record["source"]==source and (record["seed"],record["update"],record["panel"])==job,"identity")
        return digest(receipt)
    records={}
    failed=[]
    start=time.time()
    active={}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while jobs or active:
            for ticket,job in list(active.items()):
                if ticket.done():
                    name=key(*job)
                    del active[ticket]
                    try:
                        records[name]=ticket.result()
                        print("verified",kind,len(records),name,time.time(),flush=True)
                    except Exception:
                        failed.append(name)
                        traceback.print_exc()
            for job in list(jobs):
                if len(active)>=workers: break
                name=key(*job)
                if (root/dep/(name+".json")).exists():
                    jobs.remove(job)
                    active[pool.submit(run,job)]=job
                elif (root/("states.json" if dep=="receipts" else "swaps.json")).exists():
                    if not (root/dep/(name+".json")).exists():
                        failed.append(name)
                        jobs.remove(job)
            if time.time()-start>21600: raise TimeoutError("dependency not ready")
            if jobs or active: time.sleep(2)
    save(root/(kind+".json"),dict(start=start,end=time.time(),workers=workers,queue=digest(__file__),
         program=source,records=records,failed=failed))
    check(not failed,"unfinished jobs")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("kind",choices=("swaps","results","paths"))
    cli.add_argument("--workers",type=int,choices=range(1,17),required=True)
    args=cli.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","CPU")
    dispatch(args.root.resolve(),args.kind,args.workers)
