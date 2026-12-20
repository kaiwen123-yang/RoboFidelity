"""Prospective physical error measurements on independent Go2 CPU worlds."""
import fcntl
import io
import json
import os
from pathlib import Path
import sys
import time
import zipfile
import traceback
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_behavior_shadow as shadow
from tools.rf_behavior_probe_report import summarize
from tools.rf_world_state import check,load,save,digest


def exposure(file,model):
    result={}
    with zipfile.ZipFile(file) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".npz"):continue
            seed=name.split("/")[-1].split("-")[0]
            with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as data:
                x=data["features"]
                n=int(np.count_nonzero(x[:,0]))
                vals=dict(opportunities=n,weak=n<=7,unloaded=int(np.count_nonzero(x[:,2])),
                          loaded_feet=float(x[:,31].mean()),joint_rate=float(x[:,18].mean()),
                          angular_rate=float(x[:,12].mean()),side_imbalance=float(x[:,34].mean()),
                          fore_hind_imbalance=float(x[:,33].mean()))
                for axis,reference in [("N","T"),("L","Q")]:
                    ref=data[reference]
                    known=(ref[...,6]>0).any(1)
                    low=(data[axis][...,6]>0).any(1)
                    unit=model["models"][axis]["unit"][4]
                    errors=np.log1p(data[axis+"_magnitude"][:,:,4].astype(float)/unit).clip(0,8)
                    v=dict(reference=int(known.sum()),zero_exposure=not bool(known.any()),
                           miss=int((known&~low).sum()),extra=int((~known&low).sum()),
                           all_cost=errors.mean(0).tolist(),active_sum=errors[known].sum(0).tolist(),
                           active_mean=errors[known].mean(0).tolist() if known.any() else None)
                    for kind in [axis,"H"]:
                        d=data[kind][:,8:]-ref[:,8:]
                        v[kind]=dict(body=float(abs(d[:,:,3]).mean()),lateral=float(abs(d[:,:,9]).mean()),
                                  progress=float(abs(d[:,:,8]).mean()),stop=float(abs(d[:,:,1]).mean()),
                                  restart=float(abs(d[:,:,2]).mean()),swap_net=float(abs(d[:,:,6].sum(1)).mean()),
                                  swap_timing=float(abs(d[:,:,6]).sum(1).mean()))
                    vals[axis]=v
                result[seed]=vals
    check(len(result)==8,"sample coverage")
    return result


def run(root):
    design=load(root/"design.json")
    check(digest(__file__)==design["programs"]["tools/rf_balance_probe.py"],"probe version")
    model=load(root/"models/local.json")
    pending=[(w,u) for w in design["order"] for u in (128,384)]
    errors=set()
    print("registered",len(pending),flush=True)
    while pending:
        for w,u in list(pending):
            source=root/"run"/w/f"forecast-{u}.json"
            if not source.exists():continue
            name=f"{w}-probe{u}"
            summary=root/"checks"/(name+".json")
            out=root/"checks"/(name+"-exposure.json")
            arc=root/"bundles"/(name+".zip")
            if out.exists():
                check(load(out)["summary"]==digest(summary),"completed probe")
                pending.remove((w,u));continue
            try:
                if not arc.exists():shadow.run(root,w,u)
                item=summarize(root,arc,w,u)
                check(all(r["checkpoint"]==load(source)["rows"][s]["checkpoint"] for s,r in item["seeds"].items()),"snapshot")
                if not summary.exists():save(summary,item)
                check(load(summary)==item,"repeated probe")
                data=exposure(arc,model)
                at=load(root/"run"/w/"live.json")["update"]
                save(out,dict(summary=digest(summary),forecast=digest(source),at=at,created=time.time(),
                              prospective=at<512,rows=data,source=digest(__file__)))
                print("probe",name,at,digest(out),flush=True)
            except Exception:
                errors.add(name)
                traceback.print_exc()
                print("probe retained for investigation",name,flush=True)
            pending.remove((w,u))
        if pending:time.sleep(35)
    status=root/"checks/probes-complete.json"
    if not status.exists():save(status,dict(errors=sorted(errors),planned=2*len(design["order"])))
    check(not errors,"missing probe outputs")


if __name__=="__main__":
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    root=Path(sys.argv[1]).resolve()
    with (root/"probe.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(root)
