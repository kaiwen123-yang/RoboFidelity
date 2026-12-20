"""Fixed Go2 development inputs only. No new cohort outcome can enter a training feature."""
import sys
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor
import io
import json
import zipfile
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import check,load,save,digest
from tools.rf_go2_persistence import SHARED
from robofidelity import balance20 as b

TARGETS=("progress","stop","restart","pose","exchange")
HISTORY=("mean_reward","speed_mae","abs_lateral","heading_mae","actor_delta","curvature_rad2","mirror_residual")
EVENTS=("falls","locked_windows","exchange_events")
PHYSICAL=(0,1,2,3,4,5,6,7,8,9,10,11,12,14,17,20)


def tail(y,ref,unit):
    # Like the original intervention, one different physics tick followed by 15 feedback ticks.
    # Keep a net event term and an instantaneous term so a transient shift is cheaper than a loss.
    d=y[:,8:].astype(float)-ref[:,8:]
    pos=np.maximum(d,0.)
    cost=np.stack([(pos[:,:,0]+2.5*abs(d[:,:,8])).mean(1),
        (pos[:,:,1]+np.maximum(-d[:,:,7],0)).mean(1),pos[:,:,2].mean(1),
        (10*abs(d[:,:,3])+10*abs(d[:,:,9])+4*(pos[:,:,4]+pos[:,:,5])).mean(1),
        .5*(abs(d[:,:,6]).mean(1)+abs(d[:,:,6].mean(1)))],1)
    return np.log1p(cost/unit).clip(0,8)


def panel(job):
    base,w,u=job
    p=base/"bundles"/f"{w}-probe{u}.zip"
    manifest=load(base/"checks"/f"{w}-probe{u}.json")
    check(digest(p)==manifest["archive"],"archive")
    model=load(base/"models/local.json")["models"]
    analysis=load(base/"analysis"/(w+".json"))
    result=[]
    with zipfile.ZipFile(p) as z:
        for name in sorted(z.namelist()):
            if not name.endswith(".npz"):continue
            meta=json.loads(z.read(name[:-3]+"json"))
            content=z.read(name)
            seed=str(meta["seed"])
            check(meta["wave"]==w and meta["update"]==u and hashlib.sha256(content).hexdigest()==meta["file"]
                  and meta["snapshot"]==manifest["seeds"][seed]["checkpoint"],"parent")
            final=analysis["scores"]["512"]["rows"][seed]
            severity=np.array([final["before"]/960,final["settle"]/960,final["restart"]/960,
                           max(final["unfinished"]/960,final["fall"]/1152),final["exchange"]/960])
            with np.load(io.BytesIO(content),allow_pickle=False) as a:
                x=a["features"].astype(float)
                for axis,ref in [("N","T"),("L","Q")]:
                    unit=np.asarray(model[axis]["unit"][:5])
                    low=tail(a[axis],a[ref],unit)
                    high=tail(a["H"],a[ref],unit)
                    delta=low-high
                    check(x.shape==(320,39) and delta.shape==(320,5),"shape")
                    result.append((axis,u,w,int(seed),x,delta,severity))
    check(len(result)==16,"eight policies on both axes")
    return result


def calibrate(rows,used):
    x=np.concatenate([r[4] for r in rows])[:,used]
    d=np.concatenate([r[5] for r in rows])
    weighted=np.concatenate([r[5]*(1+3*r[6]) for r in rows])
    y=np.stack([weighted.mean(1),d.mean(1)],1)
    avg=x.mean(0);sd=x.std(0).clip(.001)
    rng=np.random.default_rng(61220)
    wt=rng.normal(size=(len(used),96))/np.sqrt(len(used))
    bias=rng.normal(size=96)*.5
    z=((x-avg)/sd).clip(-5,5)
    a=np.column_stack((z,np.tanh(z@wt+bias)))
    groups=a.reshape(-1,16,a.shape[1])
    within=(groups-groups.mean(1,keepdims=True)).reshape(a.shape)
    beta=np.linalg.solve(within.T@within+.002*len(x)*np.eye(within.shape[1]),within.T@y)
    check(np.isfinite(beta).all(),"bad fit")
    return dict(used=list(used),mean=avg.tolist(),sd=sd.tolist(),weight=wt.tolist(),bias=bias.tolist(),
                beta=beta.tolist(),positions=len(x))


def history(folder,k,seeds):
    def prefix(file):
        with file.open("rb") as f:
            rows=[json.loads(next(f)) for i in range(k)]
        check(all(row["update"]==j for j,row in enumerate(rows,1)),"prefix clock")
        return rows
    stats=np.array([row["stats"] for row in prefix(folder/"blocks.jsonl")])
    values=[]
    for i,s in enumerate(seeds):
        hist=prefix(folder/str(s)/"progress.jsonl")
        # Equal 64-update windows. All data available before the evaluation.
        results=[]
        for lo in (k-64,k-128):
            rows=hist[lo:lo+64]
            metrics=[np.mean([row[key] for row in rows]) for key in HISTORY]
            counts=[np.log1p(sum(row["counts"][key] for row in rows)) for key in EVENTS]
            fields=stats[lo:lo+64,i][:,PHYSICAL].mean(0)
            results.append(np.array([*metrics,*counts,*fields]))
        values.append(np.stack([results[0],results[0]-results[1]],1).flatten())
    return np.stack(values)


def model(x,y):
    mean=x.mean(0);sd=x.std(0).clip(1e-6)
    z=((x-mean)/sd).clip(-4,4)
    beta=np.linalg.solve(z.T@z+.35*len(x)*np.eye(z.shape[1]),z.T@(y-y.mean(0)))
    return dict(mean=mean.tolist(),sd=sd.tolist(),beta=beta.tolist(),prior=y.mean(0).tolist())


def forecast(x,m):
    n=len(m["mean"])
    z=((x[:,:n]-m["mean"])/m["sd"]).clip(-4,4)
    return np.clip(z@m["beta"]+m["prior"],0,1)


def prepare(base,dest):
    from tools.rf_behavior_review import truth
    waves=[f"c{j:02d}-{k}" for j in (1,2) for k in SHARED]
    jobs=[(base,w,u) for w in waves for u in (128,384)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        data=[row for part in pool.map(panel,jobs) for row in part]
    seeds=sorted({r[3] for r in data})
    check(seeds==list(range(941001,941017)) and len(data)==768,"old inputs")
    trained={}
    for axis in ("N","L"):
        for u in (128,384):
            refs=[r for r in data if r[0]==axis and r[1]==u]
            trained[f"{axis}{u}"]={k:calibrate(refs,cols) for k,cols in [("whole",b.WHOLE),("phys",b.PHYS)]}
    forecasts={};diagnostics={}
    for u in b.STEPS:
        xs=[];ys=[]
        for w in waves:
            rec=load(base/"records"/(w+".json"))
            a=load(base/"analysis"/(w+".json"))
            folder=base/"run"/w
            check(digest(folder/"blocks.jsonl")==rec["blocks"] and a["train"]==digest(base/"records"/(w+".json")),"binding")
            if u==128:
                check(all(digest(folder/s/"progress.jsonl")==h for s,h in rec["logs"].items()),"history")
            xs.append(history(folder,u,rec["seeds"]))
            ys.extend([truth(a["scores"]["512"]["rows"][str(s)]) for s in rec["seeds"]])
        x=np.concatenate(xs);y=np.array(ys)
        results={};dev={}
        for name,n in [("body_history",20),("body_physics",x.shape[1])]:
            results[name]=model(x[:,:n],y)
            prev=model(x[:96,:n],y[:96])
            dev[name]=(100*abs(forecast(x[96:],prev)-y[96:])).mean(0).tolist()
        forecasts[str(u)]=results;diagnostics[str(u)]=dev
    product=dict(schema="rf.balance.frozen.1",trained=seeds,targets=list(TARGETS),
        selectors=trained,forecast=forecasts,old_test_mae_pp=diagnostics,
        panels={f"{w}-{u}":digest(base/"bundles"/f"{w}-probe{u}.zip") for _,w,u in jobs},
        outcomes={w:digest(base/"analysis"/(w+".json")) for w in waves},
        source=digest(__file__),code=digest(b.__file__))
    if not dest.exists():save(dest,product)
    check(load(dest)==product,"refit changed")
    print(digest(dest),diagnostics,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path);p.add_argument("dest",type=Path)
    a=p.parse_args()
    prepare(a.base,a.dest)
