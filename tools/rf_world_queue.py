"""Finite CPU queue. Never activates CUDA or launches the existing training entry points."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from rf_world_state import SEEDS,UPDATES,key,load,check,save,digest,ROOT


def jobs():
    return [(s,u,p) for p in (0,1) for u in (64,512,256,384) for s in SEEDS]


def states(root,workers):
    spec=load(root/"design.json")
    script=ROOT/"tools/rf_world_state.py"
    check(spec["inputs"]["tools/rf_world_state.py"]==digest(script),"source")
    def one(job):
        name=key(*job)
        record=root/"receipts"/(name+".json")
        if not record.is_file():
            check(not (root/"raw"/(name+".npz")).exists(),"partial file")
            with (root/"logs"/(name+".log")).open("xb") as f:
                subprocess.run([sys.executable,"-B","-u",str(script),str(root),*map(str,job)],
                               stdout=f,stderr=subprocess.STDOUT,check=True)
        r=load(record)
        check(not r["trial"] and (r["seed"],r["update"],r["panel"])==job and
              r["design"]==digest(root/"design.json") and r["probe_actions"]==2560 and
              r["parent_repeats"]==320 and not r["warnings"] and
              r["file"]==digest(root/"raw"/(name+".npz")),"state receipt")
        return digest(record)
    results={}
    failed=[]
    started=time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,job):key(*job) for job in jobs()}
        for task in as_completed(pending):
            name=pending[task]
            try:
                results[name]=task.result()
                print("verified",len(results),name,time.time(),flush=True)
            except Exception:
                failed.append(name)
                traceback.print_exc()
    save(root/"states.json",dict(start=started,end=time.time(),workers=workers,
         source=digest(__file__),records=results,failed=failed))
    check(not failed and len(results)==64,"queue incomplete")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,17),default=12)
    a=p.parse_args()
    check(__debug__ and os.environ["CODEX_HOOK"]=="0" and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","cpu")
    states(a.root.resolve(),a.workers)
