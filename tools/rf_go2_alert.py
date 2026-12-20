"""Go2 exchange-attrition warning. Read-only training inputs; no intervention or tuning."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools.rf_world_state import load,digest,check,save
from tools.rf_behavior_snapshot import collect,report
from tools.rf_behavior_campaign import label,seeds
from tools.rf_behavior_admission import DESIGN
from tools import rf_behavior_ship_d54 as ship,rf_go2_dispatch as target

PIN=384


def features(lines):
    if len(lines)!=PIN:raise ValueError("incomplete prefix")
    rows=[json.loads(s) for s in lines]
    check(all(r["update"]==i and r["policy_decisions"]==16384*i
              for i,r in enumerate(rows,1)),"clock drift")
    series=[sum(r["counts"]["exchange_events"] for r in rows[i:i+64]) for i in range(0,PIN,64)]
    ratio=(series[5]+1)/(series[2]+1)
    return dict(training_counts=series,ratio=ratio,alarm=bool(ratio<.5),prefix=hashlib.sha256(b"".join(lines)).hexdigest(),
                update_time=rows[-1]["at"])


def outcomes(rows):
    pred=np.array([r["alarm"] for r in rows])
    actual=np.array([r["exchange"]>=480 for r in rows])
    other=np.array([r["passed"]<480 for r in rows])
    def confusion(bits):
        tp,fp,fn,tn=[int(v.sum()) for v in (pred&bits,pred&~bits,~pred&bits,~pred&~bits)]
        return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/(tp+fp) if tp+fp else None,
                    recall=tp/(tp+fn) if tp+fn else None)
    return dict(n=len(rows),seeds=len({r["seed"] for r in rows}),exchange=confusion(actual),any_failure=confusion(other))


def read_wave(root,w):
    path=root/"run"/w
    run=load(path/"run.json")
    check(run["seeds"]==load(root/"design.json")["waves"][w]["seeds"],"seed drift")
    data={}
    for seed in run["seeds"]:
        with (path/str(seed)/"progress.jsonl").open("rb") as f:
            lines=[next(f) for _ in range(PIN)]
        data[str(seed)]=features(lines)
    return data


def scored(root,w,forecasts):
    rec=load(root/"records"/(w+".json"))
    a=load(root/"analysis"/(w+".json"))
    check(a["train"]==digest(root/"records"/(w+".json")) and rec["design"]==DESIGN and
          forecasts==read_wave(root,w),"unaligned forecast")
    rows=[]
    for s,f in forecasts.items():
        p=root/"run"/w/s/"progress.jsonl"
        check(rec["logs"][s]==digest(p),"log drift")
        y=a["scores"]["512"]["rows"][s]
        end=[json.loads(l)["counts"]["exchange_events"] for l in p.read_bytes().splitlines()]
        check(len(end)==512,"incomplete")
        rows.append(dict(wave=w,seed=int(s),**f,exchange=y["exchange"],passed=y["passed"],fall=y["fall"],
                         training_final64=sum(end[-64:])))
    return rows


def snapshot(root,dest):
    rows=[]
    for p in sorted((root/"analysis").glob("c0[12]-*.json")):
        rows.extend(scored(root,p.stem,read_wave(root,p.stem)))
    doc=dict(source=digest(__file__),phase="retrospective",rows=rows,metrics=outcomes(rows))
    save(dest,doc)
    print("retrospective",doc["metrics"],flush=True)


def publish(f):
    with patch.multiple(ship,TAG=target.TAG,RID=target.RID,API=target.BASE+str(target.RID),
                        UPLOAD=target.UP,DOWNLOAD=target.RAW):
        remote=ship.Release()
        remote.refresh()
        proof=remote.upload(f,f.name,digest(f))
        print(ship.now(),"verified",f.name,proof["id"],flush=True)
        return proof


def follow(root,out):
    check(digest(root/"design.json")==DESIGN,"unregistered")
    folder=out/"alarms"
    folder.mkdir(exist_ok=True)
    with (folder/"alert.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_NB|fcntl.LOCK_EX)
        print(ship.now(),"waiting for screened waves",digest(__file__),flush=True)
        target_file=out/"screening-complete.json"
        while not ((root/"review/c02.json").exists() and (root/"screen.json").exists()):
            check(not (root.parent/"log/rfb_resume.rc").exists() or (root/"finished.json").is_file(),"owner failed")
            time.sleep(20)
        if not target_file.exists():
            rows=collect(root,1)+collect(root,2)
            check(len(rows)==208,"screen coverage")
            save(target_file,dict(summary=report(rows),rows=rows,selection=load(root/"screen.json"),
                                  source=digest(__file__)))
        print(ship.now(),"screen complete",digest(target_file),flush=True)
        if not load(root/"screen.json")["keep"]:return
        mailed=folder/"verified.json"
        sent=load(mailed) if mailed.exists() else {}
        done=set()
        while True:
            for b in range(2,6):
                plan=root/"plan"/f"c{b+1:02d}.json"
                if not plan.exists():continue
                group=load(plan)
                waves=[label(b,m) for m in group["arms"]]
                for w in waves:
                    if w in done:continue
                    live=root/"run"/w/"live.json"
                    if not live.exists() or load(live)["update"]<PIN:continue
                    path=folder/f"prefix-{w}.json"
                    if not path.exists():
                        data=read_wave(root,w)
                        u=load(live)["update"]
                        save(path,dict(wave=w,created=time.time(),at=u,prospective=u<512,
                                       forecasts=data,source=digest(__file__)))
                        print(ship.now(),"issued",w,u,digest(path),flush=True)
                    done.add(w)
                if not set(waves)<=done:continue
                result=folder/f"alerts-c{b+1:02d}.json"
                if result.exists() or not all((root/"review"/(w+".json")).exists() for w in waves):continue
                valid=[];late=[]
                for w in waves:
                    pred=load(folder/f"prefix-{w}.json")
                    end=load(root/"records"/(w+".json"))["clock"]["ended"]
                    rows=scored(root,w,pred["forecasts"])
                    if pred["prospective"] and pred["created"]<end:valid.extend(rows)
                    else:late.append(w)
                save(result,dict(source=digest(__file__),rows=valid,missed=late,
                                 metrics=outcomes(valid) if valid else None))
            for p in sorted(folder.glob("*.json")):
                if p==mailed or p.name in sent:continue
                try:
                    sent[p.name]=publish(p)
                    ship.save(mailed,sent)
                except Exception as e:
                    print(ship.now(),"pending",p.name,type(e).__name__,flush=True)
                    break
            if len(list(folder.glob("alerts-c*.json")))==4 and len(sent)==len(done)+4:return
            if (root.parent/"log/rfb_resume.rc").exists():
                check((root/"finished.json").exists(),"owner failed")
            time.sleep(40)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--snapshot",action="store_true")
    args=p.parse_args()
    check(os.getenv("CUDA_VISIBLE_DEVICES")=="-1" and os.getenv("CODEX_HOOK")=="0","cpu")
    if args.snapshot:snapshot(args.base,args.out)
    else:follow(args.base,args.out)
