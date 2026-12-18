"""Measure intermediate sensitivity without opening any control evaluation results."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from pathlib import Path
import os
import argparse
import time
import traceback
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_quality_probe as src
from tools.rf_world_state import check,load,digest,save,STARTS

PERMS=(62101,62102)


def one(root,case):
    import torch as t
    from torch.distributions import Normal
    import numpy as np
    from tools import rf_quality_rules as qr,rf_quality_targets as tg,rf_world_ppo as pr
    st=src.st
    st.bind()
    arm,s,u=case
    name=src.tag(*case)
    out=root/"impact"/(name+".json")
    if not out.exists():
        parent=root/"receipts"/(name+".json")
        meta=load(parent)
        path=root/"raw"/(name+".npz")
        check(meta["file"]==digest(path) and meta["design"]==digest(root/"design.json") and not meta["trial"],"input")
        nets,h=src.networks(root,arm,s,u)
        check(h==meta["weights"],"checkpoint state")
        with np.load(path,allow_pickle=False) as f:
            data={k:t.from_numpy(f[k]) for k in f.files if k!="state"}
        params=qr.models(root,"L")
        rows=[]
        for j,start in enumerate(STARTS):
            z=pr.block(data,j)
            with t.no_grad():
                raw,_,_,old=qr.base.inputs(qr.rank.prior(z),nets,params[2],"L")
                predicted=qr.decisions(raw,old,params)
                forecast={k:float(predicted["risks"][...,i].mean()) for i,k in enumerate(qr.HEADS)}
                forecast.update(event=float(z["sg"].ne(0).float().mean()),
                    eligible=float((predicted["priority"]>0).float().mean()),
                    reserve=float((predicted["conf"]>params[0]["cut"]).float().mean()),
                    spread=float(predicted["votes"].std(0).mean()),
                    score=float(predicted["blend"].mean()),critic=float(z["old"].mean()))
            orders=[];ratios=[]
            for perm in PERMS:
                replay=pr.Replay(nets,z,pr.block(data,(j+1)%5),u,start,perm)
                high=replay.update(pr.variant(z,"H"))
                with t.no_grad():
                    pi=Normal(replay.actor(replay.obs),replay.ls.exp())
                    ratios.append((pi.log_prob(replay.raw).sum(1)-replay.logp).exp().double())
                low=replay.update(pr.variant(z,"L"))
                measured=pr.distance(low,high)
                measured["command_rad"]=float(((low[1].tanh()-high[1].tanh())*replay.scale).square().mean().sqrt())
                orders.append(measured)
            with t.no_grad():
                values=tg.components(z,nets,"L","H",ratios)
                measure={k:float(values[...,i].mean()) for i,k in enumerate(tg.SIGNALS)}
                measure.update(clip_any=float((values[...,tg.SIGNALS.index("clip")]>0).float().mean()),
                    raw_clock=float((z["Hraw_swap"]!=z["H_swap"]).float().mean()),
                    advantage_change=float((pr.advantages(z,pr.variant(z,"L"))[1].sign()!=
                                     pr.advantages(z,pr.variant(z,"H"))[1].sign()).float().mean()),
                    tracking=float((z["H_speed"]-z["cmd"][...,0]).abs().mean()),
                    fall=float(z["H_fall"].double().mean()))
                for k in ("command_rad","relative2","absolute","kl","delta_pct"):
                    measure[k]=sum(v[k] for v in orders)/len(orders)
            rows.append(dict(start=start,pre=forecast,measured=measure,orders=orders))
        save(out,dict(arm=arm,seed=s,update=u,windows=rows,source=digest(__file__),receipt=digest(parent),
                      model=digest(root/"models/quality.json"),perms=PERMS,resets=meta["resets"]))
    check(load(out)["source"]==digest(__file__),"impact")
    return digest(out)


def batch(root,workers):
    start=time.time()
    (root/"impact").mkdir(exist_ok=True)
    jobs=[g[0] for g in src.cases(src.manifest(root))]
    records={};failed=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending={}
        while jobs or pending:
            for case in list(jobs):
                if len(pending)>=workers*3:break
                name=src.tag(*case)
                if (root/"receipts"/(name+".json")).is_file():
                    pending[pool.submit(one,root,case)]=name
                    jobs.remove(case)
                elif (root/"probe.json").exists() and name not in load(root/"probe.json")["records"]:
                    failed.append(name);jobs.remove(case)
            if not pending:
                if jobs:time.sleep(5)
                continue
            done,_=wait(pending,timeout=5,return_when=FIRST_COMPLETED)
            for task in done:
                name=pending.pop(task)
                try:
                    records[name]=task.result()
                    print("verified",len(records),name,time.time(),flush=True)
                except Exception:
                    failed.append(name);traceback.print_exc()
                    if not records and len(failed)>3:raise
            check(time.time()-start<7200,"probe deadline")
    save(root/"impact.json",dict(start=start,end=time.time(),workers=workers,records=records,
                                 failed=failed,source=digest(__file__)))
    check(not failed and len(records)==368,"incomplete")


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("--workers",type=int,default=2)
    args=a.parse_args()
    check(__debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0","cpu")
    batch(args.root,args.workers)
