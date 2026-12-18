"""Fresh allocations on common 16-world parent rows. No validation outcomes are used for calibration."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
import os
import subprocess
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,save,check,key,TEST,digest,STARTS
from tools import rf_quality_targets as tg


def task(root,s,u,p):
    import numpy as np
    import torch as t
    from tools import rf_quality_rules as qr,rf_world_ppo as pr,rf_world_state as st
    st.bind()
    check((s,u,p) in tg.cases() and s in TEST,"test split")
    name=key(s,u,p)
    src=root.parent/"gain18"
    nets=st.networks(src,s,u)
    panel=pr.read(src,s,u,p)
    f=root/"targets"/(name+".json")
    check(digest(f)==load(root/"targets.json")["records"][name] and digest(f.with_suffix(".npz"))==load(f)["raw"]
          and load(f)["receipt"]==digest(src/"receipts"/(name+".json")),"target binding")
    with np.load(f.with_suffix(".npz"),allow_pickle=False) as z:targets={k:t.from_numpy(z[k]) for k in z.files}
    results=[];tic=time.monotonic()
    for axis,ref in pr.AXES.items():
        params=qr.models(root,axis)
        for i,start in enumerate(STARTS):
            z=pr.block(panel,i)
            seed=516011+100000*s+100*u+10*p+start
            masks,features,forced=qr.allocate(z,nets,axis,params,seed)
            stripped={k:v.clone() for k,v in qr.rank.prior(z).items()}
            for v in stripped.values():v[17:]=0
            shorter=qr.allocate(stripped,nets,axis,params,seed)[0]
            check(all(t.equal(m[:17],shorter[k][:17]) for k,m in masks.items()),"future changed prefix")
            lo=pr.variant(z,axis);hi=pr.variant(z,"H")
            def hybrid(m):
                return tuple(t.where(m if x.ndim==2 else m[...,None],y,x) for x,y in zip(lo,hi))
            plans={k:hybrid(m) for k,m in masks.items()}
            plans.update(low=lo,high=hi)
            y=targets[axis+"_y"][32*i:32*i+32]
            entries={}
            for k in plans:
                m=masks[k] if k in masks else t.full((32,16),k=="high")
                picked=t.where(m[...,None],y[:,:,1],y[:,:,0])
                entries[k]=dict(mask=np.packbits(m.numpy()).tobytes().hex(),
                        sums=picked.sum((0,1)).tolist(),orders=[])
            for perm in tg.CHECKS:
                worker=pr.Replay(nets,z,pr.block(panel,(i+1)%5),u,start,perm)
                truth=worker.update(pr.variant(z,ref))
                outputs={k:worker.update(inputs) for k,inputs in plans.items()}
                check(all(t.equal(x,y) for x,y in zip(worker.update(hi),outputs["high"])),"repeat")
                for k,v in outputs.items():
                    d=pr.distance(v,truth)
                    entries[k]["orders"].append([d["relative2"],d["kl"],pr.distance(v,outputs["high"])["relative2"]])
            results.append(dict(axis=axis,start=start,metrics=entries,forced=forced,cut=17))
            print(name,start,axis,round(time.monotonic()-tic,1),flush=True)
    save(root/"rank"/(name+".json"),dict(source=digest(__file__),rules=digest(qr.__file__),
          seed=s,update=u,panel=p,input=digest(f),model=digest(root/"models/quality.json"),
          orders=tg.CHECKS,signals=tg.SIGNALS,results=results,seconds=time.monotonic()-tic))


def run(root,workers):
    (root/"rank").mkdir(exist_ok=True)
    jobs=[case for case in tg.cases() if case[0] in TEST]
    start=time.time()
    def one(case):
        name=key(*case)
        path=root/"rank"/(name+".json")
        if not path.exists():
            with (root/"logs"/("rank-"+name+".log")).open("xb") as stream:
                subprocess.run([sys.executable,"-u","-B",__file__,str(root),"--case",*map(str,case)],
                    check=True,stdout=stream,stderr=subprocess.STDOUT)
        check(load(path)["source"]==digest(__file__) and len(load(path)["results"])==10,"result")
        return digest(path)
    records={};failed=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending={pool.submit(one,job):key(*job) for job in jobs}
        for f in as_completed(pending):
            name=pending[f]
            try:
                records[name]=f.result()
                print("verified",len(records),name,flush=True)
            except Exception:
                failed.append(name);traceback.print_exc()
    save(root/"rank.json",dict(start=start,end=time.time(),workers=workers,source=digest(__file__),
         records=records,failed=failed))
    check(not failed,"rank failures")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--case",type=int,nargs=3)
    p.add_argument("--workers",type=int,default=8)
    a=p.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","CPU")
    if a.case:task(a.root,*a.case)
    else:run(a.root,a.workers)
