"""Confirm the fixed short-horizon selector on future rollout probes, independently of PPO."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import time
import json
import fcntl
import os
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_go2_persistence as fit
from tools.rf_behavior_campaign import label,seeds
from tools.rf_go2_alert import publish
from tools.rf_world_state import check,load,save,digest
from tools.rf_behavior_admission import DESIGN


def evaluate(train,panels,wave,step):
    rows=[]
    for axis in ("L","N"):
        tr=[r for r in train if r[0]==axis and r[2]==step]
        te=[r for r in panels if r[0]==axis and r[2]==step]
        check(len(tr)==96 and len(te)==8 and not set(x[3] for x in tr)&set(x[3] for x in te),"holdout")
        pred=fit.learn(tr,te)
        physical=fit.learn(tr,te,[9,11,12,13,16,17,18,19,26,27,28,29,30,31,32,33])
        for j,r in enumerate(te):
            ax,w,u,s,x,y,base,ct=r
            low=y[:,0,0].reshape(20,16)
            high=y[:,1,0].reshape(20,16)
            cand={**base,**{k:fit.top(pred[j,:,:,i],4) for i,k in enumerate(fit.NAMES)},
                  "physical":fit.top(physical[j,:,:,0],4)}
            check(all((v.sum(1)==4).all() for v in cand.values()) and w==wave,"identity")
            scores={k:float(np.where(m,high,low).mean()) for k,m in cand.items()}
            scores["uniform"]=float((.75*low+.25*high).mean())
            rows.append(dict(wave=w,axis=ax,step=u,seed=s,cost=scores,events=ct))
    return rows


def summary(rows):
    keys=sorted({r["seed"] for r in rows})
    out={}
    for axis in ("N","L"):
        for u in (384,128):
            vals=[r for r in rows if r["axis"]==axis and r["step"]==u]
            methods=list(vals[0]["cost"])
            avg=lambda s,m:float(np.mean([v["cost"][m] for v in vals if v["seed"]==s]))
            data={m:[avg(s,m) for s in keys] for m in methods}
            out[axis+str(u)]={m:fit.estimate(np.subtract(data[m],data["tail"])) for m in methods}
    return out


def run(root,out,check_only):
    check(digest(root/"design.json")==DESIGN,"design")
    jobs=[(root,"c01-"+m,u) for m in fit.SHARED for u in (128,384)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        train=[r for panel in pool.map(fit.read_panel,jobs) for r in panel]
    check(len(train)==384,"candidate calibration")
    # Exactly reproduce a completed discovery group before opening the new split.
    trial=fit.read_panel((root,"c02-N_event",384))
    sample=evaluate(train,trial,"c02-N_event",384)
    saved=load(out/"persistence.json")
    check(saved["source"]==digest(fit.__file__),"different model")
    for row in sample:
        original,=[z for a in saved["results"] if a["axis"]==row["axis"] and a["update"]==384
                   for z in a["rows"] if z["wave"]==row["wave"] and z["seed"]==row["seed"]]
        check(all(abs(v-original["cost"][k][0])<1.e-10 for k,v in row["cost"].items()),"score drift")
    print("verified discovery replay across axes",len(sample),flush=True)
    if check_only:return
    folder=out/"validation"
    folder.mkdir(exist_ok=True)
    proof=dict(design=DESIGN,model=digest(fit.__file__),code=digest(__file__),
               primary="N384 full 16-step cost, tail model vs event, TD, physical and outcome",
               inputs=[digest(root/"bundles"/f"{w}-probe{u}.zip") for _,w,u in jobs],
               development=seeds(0),confirmation=[seeds(i) for i in range(2,6)])
    if not (folder/"validation-plan.json").exists():save(folder/"validation-plan.json",proof)
    check(load(folder/"validation-plan.json")==proof,"plan")
    def send(p):
        receipt=p.with_suffix(".verified")
        if receipt.exists():
            check(load(receipt)["sha256"]==digest(p),"published file changed")
            return
        while True:
            try:result=publish(p)
            except Exception as exc:
                print("transfer deferred",type(exc).__name__,flush=True)
                time.sleep(120)
                continue
            save(receipt,result)
            return
    send(folder/"validation-plan.json")
    total=[]
    for b in range(2,6):
        assignment=root/"plan"/f"c{b+1:02d}.json"
        while not assignment.exists():
            if (root/"screen.json").exists() and not load(root/"screen.json")["keep"]:
                print("no candidate");return
            check(not (root.parent/"log/rfb_resume.rc").exists(),"queue closed without block")
            time.sleep(50)
        plan=load(assignment)
        check(plan["seeds"]==seeds(b) and set(plan["arms"])==set(load(root/"screen.json")["keep"]),"registered arms")
        rows=[]
        for arm in plan["arms"]:
            w=label(b,arm)
            for step in (128,384):
                probe=root/"checks"/f"{w}-probe{step}.json"
                while not probe.exists():
                    check(not (root.parent/"log/rfb_recheck.rc").exists(),"missing probe")
                    time.sleep(60)
                data=evaluate(train,fit.read_panel((root,w,step)),w,step)
                rows.extend(data)
                print("verified",w,step,len(rows),flush=True)
        result=folder/f"local-validation-c{b+1:02d}.json"
        d=dict(plan=digest(folder/"validation-plan.json"),rows=rows,comparison=summary(rows))
        if not result.exists():save(result,d)
        check(load(result)==d,"validation changed")
        send(result)
        total.extend(rows)
    final=folder/"local-validation-summary.json"
    if not final.exists():save(final,dict(comparison=summary(total),n_seeds=32))
    send(final)


if __name__=="__main__":
    check(os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","CPU")
    out=Path(sys.argv[2])
    with (out/"fresh.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(Path(sys.argv[1]),out,"--check" in sys.argv)
