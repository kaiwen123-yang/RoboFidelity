"""Run a bounded, CPU-only batch in an existing campaign; preserve failures and all raw inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,load,save,key,digest,DEV,TEST,UPDATES

UNSEEN=(128,320,448)
TASKS={"collect":"receipts","labels":"labels","score":"score","closed":"closed"}


def tasks(kind):
    if kind=="labels":
        return [(s,u,p) for p in (0,1) for u in UPDATES for s in DEV]
    return [(s,u,p) for p in (2,3) for u in UNSEEN for s in TEST]


def run(root,kind,workers):
    source=ROOT/"tools"/("rf_gain_queue.py" if kind=="collect" else f"rf_gain_{kind}.py")
    fingerprint=digest(source)
    jobs=tasks(kind)
    folder=root/TASKS[kind]
    for d in (folder,root/"logs",root/"raw"):d.mkdir(exist_ok=True)
    plan=load(root/"design.json")
    check(plan["inputs"]["tools/rf_gain_queue.py"]==digest(__file__),"different queue")
    check(not (root/(kind+".json")).exists(),"already completed")
    def execute(args):
        name=key(*args)
        dst=folder/(name+".json")
        if not dst.exists():
            check(digest(source)==fingerprint,"changed worker")
            cmd=[sys.executable,"-B","-u",str(source),str(root),*map(str,args)]
            if kind=="collect":cmd.insert(5,"one")
            with (root/"logs"/(kind+"-"+name+".log")).open("xb") as out:
                subprocess.run(cmd,check=True,stdout=out,stderr=subprocess.STDOUT)
        row=load(dst)
        check((row["seed"],row["update"],row["panel"])==args and row["design"]==digest(root/"design.json"),"identity")
        if kind=="collect":
            check(row["source"]==plan["inputs"]["tools/rf_world_state.py"] and
                  row["file"]==digest(root/"raw"/(name+".npz")) and not row["trial"] and
                  row["parent_repeats"]==320 and row["probe_actions"]==2560 and not row["warnings"],"panel")
        else:check(row["source"]==fingerprint,"worker receipt")
        return digest(dst)
    failed=[]
    results={}
    started=time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(execute,job):key(*job) for job in jobs}
        for ticket in as_completed(pending):
            name=pending[ticket]
            try:
                results[name]=ticket.result()
                print("verified",kind,len(results),name,time.time(),flush=True)
            except Exception:
                failed.append(name)
                traceback.print_exc()
    save(root/(kind+".json"),dict(kind=kind,start=started,end=time.time(),records=results,
         failed=failed,workers=workers,queue=digest(__file__),source=fingerprint,design=digest(root/"design.json")))
    check(not failed and len(results)==len(jobs),"incomplete batch")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("kind",choices=(*TASKS,"one"))
    parser.add_argument("case",nargs="*",type=int)
    parser.add_argument("--workers",type=int,choices=range(1,21),default=10)
    a=parser.parse_args()
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    if a.kind=="one":
        from tools import rf_world_state as st
        check(tuple(a.case) in tasks("collect"),"unplanned input")
        st.bind()
        with st.t.no_grad():
            st.collect(a.root,*a.case,False)
    else:run(a.root,a.kind,a.workers)
