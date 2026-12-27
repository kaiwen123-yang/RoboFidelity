"""One read-only schedule estimate. Never watches, starts, retries, cancels, or sets a deadline."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_status26 as status

BEIJING=timezone(timedelta(hours=8))
HISTORY_B0=(4862.443355237352,4859.254800554329)
RATES={"readout27":(.85,1.20), "trigger27":(.86,1.20), "grip27":(.60,1.65),
       "horizon27":(.85,1.25), "cadence27":(.83,1.25), "budget27":(.75,1.40),
       "full27":(.78,1.37), "single27":(.87,1.17), "prefix27":(.72,1.55),
       "twin27":(.62,1.85), "dense27":(.89,1.18), "anchor27":(.92,1.13)}


def seconds(s):
    t=datetime.fromisoformat(s)
    if t.tzinfo is None:
        raise ValueError("time zone")
    return t.timestamp()


def fmt(t):
    return datetime.fromtimestamp(t,BEIJING).isoformat(timespec="seconds")


def family(name,j):
    stage=j["kind"]
    if name == "readout27" and stage=="train":
        return stage+"-"+j["label"]
    if name=="grip27" and stage=="train":
        return stage+"-"+j["arm"]
    if name in ("transfer27","trigger27") and stage in ("train","prior","fixed","guard","label"):
        return stage+"-"+j["robot"]
    if name=="history27" and stage=="train":
        return stage+"-"+j["arm"]
    if name=="full27" and stage=="train":
        return stage+"-"+j["arm"]
    return stage


def estimate_wave(workers):
    """One wave ends with its slowest worker. Keep startup separate from the observed slope."""
    seconds_by_wave=defaultdict(list)
    for worker in workers:
        if worker["update"]<16:
            continue
        seconds_by_wave[worker["wave"]].append(worker["first_s"]+
            (worker["elapsed_s"]-worker["first_s"])*511/(worker["update"]-1)+3)
    samples=[max(v) for v in seconds_by_wave.values() if len(v)==4]
    return median(samples) if samples else 201326592/median(HISTORY_B0)/6+9


def workers(folder):
    out=[]
    for f in sorted(folder.glob("p*/live.json")):
        if not re.fullmatch("p[0-9]+",f.parent.name):
            continue
        q=status.read(f)
        with (f.parent/"blocks.jsonl").open("rb") as fp:
            first=json.loads(fp.readline())
        status.require(first["update"]==1 and 0<q["update"]<=512 and
                       q["from_process_s"]>=first["from_process_s"],"invalid B0 worker")
        out.append(dict(process=f.parent.name, wave=int(f.parent.name[1:])//4+1,
                        update=q["update"],elapsed_s=q["from_process_s"],first_s=first["from_process_s"]))
    return sorted(out,key=lambda x:int(x["process"][1:]))


def window_elapsed(folder, arm):
    f=folder/"logs"/(arm+".log")
    if f.exists():
        for line in reversed(f.read_text(errors="replace").splitlines()):
            cols=line.split()
            if len(cols)!=7 or cols[0]!=arm or cols[1] not in ("direct","dynamic"):
                continue
            segment,n,total=map(int,cols[2:5])
            done=segment*total+n
            limit=total*(3 if cols[1]=="dynamic" else 1)
            if not 0 < done <= limit or limit not in (512,768):
                raise ValueError("full training clock")
            return dict(slices=done,total=limit,loop_s=float(cols[5]))
    return None


def simulate(order, jobs, states, duration, width, ready_s, now, external=None):
    """Event simulation over current jobs in registration order, with no mutation of the running queue."""
    ends={}
    active=[]
    waiting=[]
    external=external or {}
    for key in order:
        cur=states.get(key,{"state":"waiting"})
        if cur["state"] in status.TERMINAL:
            ends[key]=0.
        elif cur["state"]=="running":
            left=max(2.,duration[key]-max(0,now-seconds(cur["began"])))
            ends[key]=left
            active.append(left)
        else:
            waiting.append(key)
    if width<=0 or len(active)>width:
        raise ValueError("invalid lane capacity")
    free=active+[0.]*(width-len(active))
    while waiting:
        index=min(range(width),key=free.__getitem__)
        choices=[]
        for key in waiting:
            j=jobs[key]
            before=j.get("needs",[])+j.get("after",[])
            if all(k in ends for k in before):
                start=max([free[index],ready_s,external.get(key,0.),*(ends[k] for k in before)])
                choices.append((start,key))
        if not choices:
            raise ValueError("pending dependency cycle")
        start,k=min(choices,key=lambda x:x[0])
        free[index]=ends[k]=start+duration[k]
        waiting.remove(k)
    return max(ends.values(),default=0.)


def collect(root):
    cfg=status.read(ROOT/"config/acceleration.json")["current"]["execution_20261227"]
    names=[*cfg["gpu_order"],*cfg["cpu_main_order"],*cfg["cpu_parallel"],cfg["reporter"]]
    measured=defaultdict(list)
    runs={}
    if sys.platform=="linux":
        try:
            p=subprocess.run(["tmux","list-sessions","-F","#{session_name}"], text=True,capture_output=True)
            tmux=set(p.stdout.splitlines()) if p.returncode==0 else set()
        except FileNotFoundError:
            tmux=set()
    else:
        tmux=None
    for name in names:
        base=root/name
        stamp=status.read(ROOT/f"data/review27/{name}.json")
        s=status.inspect(base,stamp)
        verified=base/"upload/verified.json"
        publication=status.read(verified)["verified"] if verified.exists() else None
        info=dict(plan=stamp["plan"],registered=stamp["task_count"],counts=s["counts"],
                  terminal=s["terminal"],verified=publication,publication=s["publish"],
                  running=[v["id"] for v in s["live"]],negative=s["negative"],issues=s["issues"],
                  waiting_for=list(s["external"]),alerts=[])
        for gate,x in s["external"].items():
            if x["status"]!="pending":
                info["alerts"].append("check prerequisite "+gate)
        if any(x["same_process"] is False for x in s["live"]):
            info["alerts"].append("recheck worker identity")
        if s["paused"]:
            info["alerts"].append("paused")
        if tmux is not None and not s["terminal"] and "rf_"+name not in tmux:
            info["alerts"].append("missing compute owner")
        if tmux is not None and not publication and "rf_ship_"+name not in tmux:
            info["alerts"].append("missing upload owner")
        st={}
        for path in (base/"state").glob("*.json"):
            if path.stem not in stamp["jobs"]:
                continue
            q=status.read(path)
            st[path.stem]=q
            if q["state"] in ("done","negative"):
                sample=seconds(q["ended"])-seconds(q["began"])
                if sample>0:
                    measured[name,family(name,stamp["jobs"][path.stem])].append(sample)
        runs[name]=(stamp,st,info)
    return cfg,runs,measured


def observed_defaults(measured, root):
    def med(batch, kind, default):
        values=measured[batch,kind]
        return median(values) if values else default
    exam=med("anchor27","judge",273.)
    rows=workers(root/"single27/runs/B0/workers")
    wave=estimate_wave(rows)
    trained={}
    for arm in ("periodic","priced"):
        live=window_elapsed(root/"full27",arm)
        pilots=[]
        for b in (1,2):
            f=root/"budget27/receipts"/f"short-{b}-{arm}.json"
            if f.is_file():
                q=status.read(f)
                if "warm_s" in q:
                    pilots.append(q["warm_s"]*512/12+q["initialized_s"]+10)
        bound=median(pilots) if pilots else (1650 if arm=="priced" else 1750)
        if live and live["slices"]>=48:
            bound=live["loop_s"]*live["total"]/live["slices"]+9
        trained[arm]=dict(estimate_s=bound,pilot_projections=pilots,live=live)
    default={
        "anchor27":{"judge":exam, "v3":8050},
        "budget27":{"verify":50, "price":94, "pilot":54},
        "full27":{"train-"+k:z["estimate_s"] for k,z in trained.items()}|{"judge":exam},
        "single27":{"v3":wave*6+4, "judge":exam},
        "prefix27":{"batch":exam},
        "twin27":{"pair":285, "check":28},
        "dense27":{"v3":4682, "judge":exam},
        "readout27":{"screen":87, **{"train-"+k:v for k,v in
                         zip(("mid-last","mid-mean","hi-mean","low-mean","energy-mean"),
                             (410,410,720,215,345),strict=True)}},
        "trigger27":{"prior-g1":16, "prior-panda":8, "train-panda":med("transfer27","train-panda",91),
                     "train-g1":med("transfer27","train-g1",185),"report":10},
        "horizon27":{"probe":2450, "report":15},
        "grip27":{"label":292, "train-native":590,"train-high":365,"train-low":235,"judge":9,
                  "test":3,"fit":4},
        "cadence27":{"train":med("history27","train-energy",350),
                     "panel":med("history27","panel",87),"guard":42,"pair":3,"report":5},
    }
    for arm in ("periodic","random","physical","event","risk","benefit"):
        default["grip27"]["train-"+arm]=272
    return default,dict(median_exam_s=exam, B0_worker_progress=rows,
                        B0_wave_s=wave,B0_live_estimate=any(sum(w["wave"]==k and w["update"]>=16
                        for w in rows)==4 for k in range(1,7)), full_arms=trained)


def forecast(root):
    cfg,runs,measured=collect(root)
    now=datetime.now(BEIJING).timestamp()
    defaults,basis=observed_defaults(measured,root)
    order=[*cfg['cpu_main_order'],*cfg['cpu_parallel'],*cfg['gpu_order'],cfg['reporter']]
    status.require(len(order)==len(set(order))==len(runs),"duplicate or missing deployment")
    edges={}
    for chain in (cfg["gpu_order"],cfg["cpu_main_order"]):
        edges.update(dict(zip(chain[1:],chain[:-1],strict=True)))
    edges.update(cfg["cpu_parallel"])
    stages={name:x[2] for name,x in runs.items()}
    # For cohorts already collecting data, use the measured whole-process medians, by kind and method.
    measured_s={n:{k:dict(count=len(v),seconds=median(v))
              for (stage,k),v in measured.items() if n==stage and v} for n in order}
    for side in ("early","central","late"):
        finish={}
        for name in order:
            stamp,states,info=runs[name]
            if info["terminal"]:
                finish[name]=0.
                continue
            dependencies=([edges[name]] if name in edges else [])+cfg["gpu_cross_dependencies"].get(name,[])
            if name==cfg["reporter"]:
                dependencies=[q["source"] for q in stamp["jobs"].values()]
            if any(a!='missing upload owner' for a in info['alerts']) or any(finish[n] is None for n in dependencies):
                finish[name]=None
                continue
            scale=RATES.get(name,(.85,1.35))
            factor=1 if side=="central" else scale[0] if side=="early" else scale[1]
            t={}
            for k,j in stamp["jobs"].items():
                family_key=family(name,j)
                observations=measured[name,family_key]
                estimate=median(observations) if observations else defaults.get(name,{}).get(family_key,3)
                t[k]=max(1.,estimate*factor)+.8
            if name in cfg["gpu_order"]:
                # One owner at a time. Serial counting overcharges tiny overlapping CPU validation steps.
                total=max([0.,*(finish[n] for n in dependencies)])
                for key in stamp["order"]:
                    cur=states.get(key,{"state":"waiting"})
                    if cur["state"] in status.TERMINAL:
                        continue
                    if cur["state"]=="running":
                        progress=max(0.,now-seconds(cur["began"]))
                        total+=max(3.,t[key]-progress)
                    else:
                        total+=t[key]
                finish[name]=total
            else:
                width=stamp["cpu_capacity"]
                extra={}
                start=max([0.,*(finish[n] for n in dependencies)])
                if name==cfg["reporter"]:
                    extra={k:finish[j["source"]] for k,j in stamp["jobs"].items()}
                    start=0.
                finish[name]=simulate(stamp["order"],stamp["jobs"],states,t,width,start,now,extra)
            if finish[name] is not None:
                info.setdefault("estimate",{})[side]=fmt(now+finish[name])
    pending=[k for k,v in stages.items() if not v["terminal"]]
    incomplete=[k for k in pending if "estimate" not in stages[k]]
    if not pending:
        end={"actual":max((x["terminal"] for x in stages.values()),key=seconds)}
    elif incomplete:
        end={"cannot_project":incomplete}
    else:
        end={s:max((stages[k]["estimate"][s] for k in pending),key=seconds) for s in ("early","central","late")}
    return dict(at=fmt(now), timezone="Asia/Shanghai",stages=stages,finish=end,
                source_sha256=status.sha(Path(__file__)),
                published_all=all(x["verified"] for x in stages.values()),
                basis=basis,measured=measured_s,
                note="Planning ranges, not confidence limits. Assumes current queued branches run, no outages. End excludes uploads.")


def line(name,r):
    short=lambda value:datetime.fromisoformat(value).astimezone(BEIJING).strftime("%m-%d %H:%M")
    if r["terminal"]:
        val="end "+short(r["terminal"])
    elif "estimate" in r:
        e=r["estimate"]
        val=f'~{short(e["central"])}  ({short(e["early"])} to {short(e["late"])})'
    else:
        val="check owner or dependency"
    count=sum(r["counts"].get(k,0) for k in status.TERMINAL)
    return f'{name:12} {count:4}/{r["registered"]:4}  {val:48} {r["publication"]}'


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root",type=Path)
    cli.add_argument("--json",action="store_true")
    args=cli.parse_args()
    result=forecast(args.root.resolve())
    if args.json:
        print(json.dumps(result,sort_keys=True,ensure_ascii=False,allow_nan=False))
    else:
        print(result["at"],result["timezone"],"finished items include all verdicts")
        for k,v in result["stages"].items():
            print(line(k,v))
        print(result["note"])
        print(result["finish"])
