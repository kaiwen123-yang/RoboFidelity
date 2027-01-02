"""Read the signed January queue once, forecast wall time, and exit. No mutation or time limit."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
import subprocess
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_status26 as status, rf_finish28 as eta
from tools.rf_pool import read,check,sha

HISTORY={"B0":("single27","B0"),"B1":("anchor27","B1"),"V24":("dense27","V24"),
         "signal":("anchor30","signal"),"periodic":("full27","periodic"),
         "rowcone":("replay29","rowcone"),"official42":("stack28","stack42"),
         "dynamic":("layout28","constant-dynamic")}
CONDITIONAL={"bwide02","bshare02","bbench02","btest02","bsolo02","beval02"}


def clocks(base):
    refs={}
    for name,(batch,arm) in HISTORY.items():
        f=base/batch
        row=read(f/"receipts"/(arm+".json"))
        check(row["eligible"] and row["id"]==arm and row["plan"]==sha(f/"plan.json"),"historical time")
        refs[name]=row["seconds"]
    r=read(base/"anchor30/receipts/signal-report.json")
    refs["judge"]=(r["wall_s"]-r["train_s"])/8
    return refs


def family(name,j):
    k=j["kind"]
    if name=="span02" and k=="span":
        return k,"measured" if j["meter"] is not None else "ordinary"
    if "fixed_quota" in j:
        return k,j["fixed_quota"],j.get("mapping","selected")
    if k=="fleet":
        return k,j["updates"],j["mode"]
    if k=="effect":
        return k,j["robot"]
    if name in ("support02","supportb02") and k=="g1":
        return k,j["arm"] if j["arm"] in ("fixed1","fixed2") else "mixed"
    if k=="matched":
        return k,j["mode"][-1]
    if name in ("cross02","shadow02"):
        return (k,j["robot"],j.get("arm") if j.get("arm") in ("fixed1","fixed2") else "mixed")
    if k in ("train","pilot"):
        return k,j.get("layout"),j.get("config") if name.startswith("fixed") else None
    if k=="judge":
        return ("judge",)
    return k,j.get("layout") if k=="v3" else None


def pending_exit(base,registration,live):
    """A child may already have left a final receipt while its parent is updating the task state."""
    written=[]
    missing=[]
    for row in live:
        if row["same_process"] is not False:
            continue
        k=row["id"]
        f=base/"receipts"/(k+".json")
        if f.is_file():
            v=read(f)
            if v.get("id")==k and v.get("plan")==registration["plan"] and \
                    v.get("job")==registration["jobs"][k] and type(v.get("eligible")) is bool:
                written.append(k)
                continue
        missing.append(k)
    return written,missing


def rate(name,j,history,latest):
    k=j["kind"]
    if name=="span02":
        if k=="existing":
            return 28.
        if k=="check":
            return 24.
        if k=="span":
            old=latest["cross02"].get(("train","panda","mixed"))
            return (median(old) if old else 86.)+(16. if j["meter"] is not None else 6.)
    if "fixed_quota" in j:
        # Extra requests go to the scalar tail unless the exact wider route wins both orders.
        scale=(20.+80.*j["fixed_quota"]/512.)/40.
        samples=latest["arena02"].get((k,"direct",None))
        reference=median(samples) if samples else (44. if k=="pilot" else history["signal"]*1.10)
        return reference*scale
    if name=="width02" and k=="replay":
        return 35.
    if k=="fleet":
        # Six separate workloads. Never assume that packing has already saved time.
        n=j["updates"]
        old=latest["arena02"].get(("train","direct",None))
        ref=median(old) if old else history["signal"]*1.14
        short=latest["arena02"].get(("pilot","direct",None))
        estimate=(median(short) if n==12 and short else ref*n/512. + 9.)
        return 6.*estimate
    if k=="effect":
        similar=latest["fork02"].get(family("fork02",j))
        return median(similar) if similar else (220. if j["robot"]=="g1" else 75.)
    if name in ("support02","supportb02"):
        if k=="control":
            return 65.
        if k=="g1":
            f=family(name,j)
            similar=latest["support02"].get(f)
            train=latest["cross02"].get(("train","g1",f[1]))
            return median(similar) if similar else ((median(train) if train else 165.)+90.)
    if k=="matched":
        prior=j["prior"]
        base=latest[prior].get(("branch",None))
        raw=median(base) if base else (695. if prior=="dog02" else 505.)
        return raw*(1.04 if j["mode"].endswith("1") else 1.16 if prior=="dog02" else 1.24)
    if name in ("cross02","shadow02") and k=="train":
        old=latest["cross02"].get(family("cross02",j))
        v=median(old) if old else (170 if j["robot"]=="g1" else 86)
        return v*(1.22 if name=="shadow02" else 1.)
    if name in ("hand02","dog02"):
        if k=="state":
            return 38.
        if k=="branch":
            return 695. if name=="dog02" else 505.
    if name=="crossfilm02":
        return 32. if k=="record" else 400.
    if name=="film02" and k=="render":
        return 1500.
    if k=="pilot":
        return 58. if name.startswith("fixed") else 44.
    if k=="verify":
        return 60.
    if k=="clock":
        return 65.
    if name=="pipeline02" and k=="measure":
        return history["judge"]*2*.80
    if k=="v3":
        return history[j["layout"]]+5
    if k=="judge":
        observed=latest["lean02"].get(("judge",))
        return (median(observed) if observed else history["judge"])+3.
    if k=="train":
        if name=="bbench02" and j.get("config")=="fixed":
            return history["rowcone"]+5.
        if name.startswith("fixed"):
            return history.get(j["config"],{"high":3100.,"low":1000.}.get(j["config"],1700.))+5.
        if j.get("layout") in ("waves","dynamic"):
            return history["dynamic"]*1.12
        base=history["signal"]
        if name in ("bbench02","btest02"):
            return 1.30*base
        if name=="lean02":
            return base
        if name.startswith("twin") or name in ("price02","repack02"):
            return (1.45 if name=="price02" else 1.30)*base
        return base*(1.10 if j.get("interval")==32 else 1.17)
    return 4.


def estimate(base,now=None):
    now=now or datetime.now(eta.BEIJING).timestamp()
    cfg=read(ROOT/"config/acceleration.json")["current"]
    study=cfg["execution_20270102"]
    names=study["gpu_order"]+list(study["cpu_after"])
    check(len(names)==len(set(names)) and set(names)=={k for k in cfg["keep_queues"] if k.endswith("02")},
          "current scope")
    references=clocks(base)
    sessions=set(subprocess.run(["tmux","list-sessions","-F","#{session_name}"],capture_output=True,
                                text=True,check=True).stdout.splitlines())
    measured=defaultdict(lambda:defaultdict(list))
    raw={}
    reports={}
    for name in names:
        d=base/name
        reg=read(ROOT/f"data/review02/{name}.json")
        s=status.inspect(d,reg)
        alerts=[]
        for key,value in s["external"].items():
            if value["status"]!="pending":
                alerts.append("check "+key)
        closing,absent=pending_exit(d,reg,s["live"])
        if absent:
            alerts.append("recheck worker without matching receipt: "+",".join(absent))
        if s["paused"]:
            alerts.append("paused")
        if not s["terminal"] and "rf_"+name not in sessions:
            alerts.append("no active owner")
        db=d/"upload/verified.json"
        pub=read(db)["verified"] if db.is_file() else None
        if not pub and "rf_ship_"+name not in sessions:
            alerts.append("no publishing owner")
        if s["issues"]:
            alerts.append("inspect terminal exceptions")
        running=[x["id"] for x in s["live"]]
        reports[name]=dict(tasks=reg["task_count"],plan=reg["plan"],counts=s["counts"],
                           running=running,finishing=closing,terminal=s["terminal"],published=pub,alerts=alerts,
                           negative=s["negative"],issues=s["issues"][:10],waiting_on=list(s["external"]))
        states={p.stem:read(p) for p in (d/"state").glob("*.json")}
        for key,v in states.items():
            if v["state"]=="done":
                r=read(d/"receipts"/(key+".json"))
                measured[name][family(name,reg["jobs"][key])].append(r["seconds"])
        raw[name]=(reg,states)
    second_started=raw.get("bwide02",({},{}))[1].get("admit",{}).get("state")
    screen=raw.get("fleet02",({},{}))[1]
    packed=screen.get("selection",{}).get("state")
    lengthy=screen.get("report",{}).get("state")
    def simulation(factor,conditional,extended,measure_packed=False):
        finish={}
        for name in names:
            reg,states=raw[name]
            upstream=study["cpu_after"].get(name,reg["gpu_after"][0].split("/")[1])
            if name in study["gpu_order"]:
                width=1
            else:
                width=reg["cpu_capacity"]
            if reports[name]["terminal"]:
                finish[name]=0
                continue
            if name in CONDITIONAL and (second_started=="negative" or
                                        (not extended and second_started!="done")):
                finish[name]=finish.get(upstream,0.)
                continue
            if name=="fleetlong02" and (packed in ("negative","blocked","failed") or
                                       lengthy in ("negative","blocked","failed") or
                                       not measure_packed and lengthy!="done"):
                finish[name]=finish.get(upstream,0.)
                continue
            duration={}
            for key,j in reg["jobs"].items():
                samples=measured[name].get(family(name,j))
                cost=(median(samples) if samples else rate(name,j,references,measured))
                if name=="compact02" and not conditional and key.startswith("selected"):
                    h=key.split("-")[0][8:]
                    if states.get("gate-"+h,{}).get("state")!="done":
                        cost=0.
                if name=="fleet02" and key.startswith("confirm-") and (
                        packed in ("negative","failed","blocked") or not measure_packed and packed!="done"):
                    cost=0.
                if j["kind"] in ("pilot","train","v3","judge","branch","matched","render","verify",
                                 "measure","clock","effect","g1","fleet","span","existing"):
                    cost*=factor
                duration[key]=max(0.,cost)+(1.5 if cost>0. else 0.)
            times=states.copy()
            if name in study["gpu_order"]:
                # GPU wall time stays serial. A simultaneous CPU gate uses its remaining
                # duration as a small serial charge, not a second active GPU.
                for k,state in states.items():
                    if state["state"]=="running" and reg["jobs"][k].get("cpu"):
                        duration[k]=max(2.,duration[k]-max(0.,now-eta.seconds(state["began"])))
                        times[k]={"state":"waiting"}
            available=finish.get(upstream,0.)
            if name=="fleet02":
                # The second block might be declined before the preceding evaluator actually releases the card.
                available=max(available,finish.get("pipeline02",0.))
            finish[name]=eta.simulate(reg["order"],reg["jobs"],times,duration,width,available,now)
        return finish
    scenarios={"faster":simulation(.85,False,False),"no_conditional":simulation(1.,False,False),
               "main":simulation(1.,True,False),"second_only":simulation(1.,True,True),
               "packing_only":simulation(1.,True,False,True),"all_planned":simulation(1.,True,True,True),
               "slower":simulation(1.22,True,True,True)}
    for k,r in reports.items():
        r["finish"]={q:r["terminal"] or eta.fmt(now+v[k]) for q,v in scenarios.items()}
        r["observed_seconds"]={"/".join(map(str,f)):dict(n=len(x),median=round(median(x),3))
                               for f,x in measured[k].items() if x}
    return dict(as_of=eta.fmt(now),historical_seconds=references,registrations=reports,
                conditional_decision=second_started,conditional=sorted(set(names)&CONDITIONAL),
                pack_selection=packed,pack_confirmation=lengthy,
                jobs=sum(r["tasks"] for r in reports.values()),forecast_end={
                    q:eta.fmt(now+max(v.values())) for q,v in scenarios.items()},
                note="Beijing time. A scheduling scenario, not a confidence interval or a deadline. "
                     "Nominal compute assumes successful gates, no lost hosts or transfer stalls. "
                     "The fast scenario omits optional guard runs. Main excludes the second block unless admitted. "
                     "Packing only includes the six-job 64-update and full tests, second only the replication. "
                     "The main clock includes the packing screen. All planned includes both unless declined. "
                     "Upload completion is separate.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--json",action="store_true")
    args=p.parse_args()
    data=estimate(args.root.resolve())
    if args.json:
        print(json.dumps(data,ensure_ascii=False,sort_keys=True,indent=2))
    else:
        print(data["as_of"],data["note"])
        for k,v in data["registrations"].items():
            print(k,v["counts"],v["terminal"] or v["finish"]["all_planned"],v["alerts"])
        print(data["forecast_end"])
