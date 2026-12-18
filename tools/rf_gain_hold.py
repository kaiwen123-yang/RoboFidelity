"""Compute paired factorial responses for unseen orders without giving the fitter access."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import os
from pathlib import Path
import sys
import subprocess
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,digest,save,load,key
from tools.rf_gain_queue import tasks


def job(root,seed,u,p):
    from tools import rf_gain_labels as lab
    lab.st.bind()
    plan=lab.check_inputs(root)
    name=key(seed,u,p)
    check((seed,u,p) in tasks("score"),"not held out")
    check(load(root/"collect.json")["records"][name]==digest(root/"receipts"/(name+".json")),"unverified")
    nets=lab.st.networks(root,seed,u)
    z=lab.read(root,seed,u,p)
    records=[]
    clock=time.monotonic()
    for i,start in enumerate(lab.STARTS):
        home=lab.random_mask(seed,u,p,start,0)
        pairs,masks=lab.factorial(home,seed,u,p,start)
        for axis,ref in lab.AXES.items():
            rows=lab.evaluate(nets,lab.block(z,i),lab.block(z,(i+1)%5),u,start,axis,ref,
                              dict(rnd0=home,**masks),plan["test_orders"])
            records.append(dict(start=start,axis=axis,pairs=pairs,orders=rows))
            print(name,start,axis,round(time.monotonic()-clock,3),flush=True)
    save(root/"hold"/(name+".json"),dict(seed=seed,update=u,panel=p,source=digest(__file__),
         engine=digest(lab.__file__),receipt=digest(root/"receipts"/(name+".json")),
         design=digest(root/"design.json"),blocks=records,seconds=time.monotonic()-clock))


def batch(root,workers):
    check(not load(root/"collect.json")["failed"],"missing states")
    (root/"hold").mkdir(exist_ok=True)
    def run(args):
        name=key(*args)
        f=root/"hold"/(name+".json")
        if not f.exists():
            with (root/"logs"/("hold-"+name+".log")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",__file__,str(root),*map(str,args)],
                               check=True,stdout=out,stderr=subprocess.STDOUT)
        x=load(f)
        check(x["source"]==digest(__file__) and len(x["blocks"])==10,"receipt")
        return digest(f)
    records={};failed=[];started=time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        todo={pool.submit(run,v):key(*v) for v in tasks("score")}
        for r in as_completed(todo):
            name=todo[r]
            try:
                records[name]=r.result()
                print("verified",len(records),name,flush=True)
            except Exception:
                failed.append(name)
                traceback.print_exc()
    save(root/"hold.json",dict(source=digest(__file__),records=records,failed=failed,workers=workers,
                               start=started,end=time.time(),design=digest(root/"design.json")))
    check(not failed and len(records)==24,"unverified")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("case",type=int,nargs="*")
    p.add_argument("--workers",type=int,choices=range(1,17),default=9)
    a=p.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1","CPU")
    if a.case:job(a.root,*a.case)
    else:batch(a.root,a.workers)
