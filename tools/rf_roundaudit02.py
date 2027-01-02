"""Read the January tmux deployment and independently re-hash every pinned source. No state mutations."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime,timedelta,timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import rf_status26 as status,rf_eta02 as estimate,rf_batch26 as driver
from tools.rf_pool import read,sha,check


def stamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def check_plan(d,expected):
    """Work from the frozen registration, not the code intended for subsequent experiments."""
    p=read(d/"plan.json")
    check(d.name==Path(p["root"]).name and Path(p["root"])==d and Path(p["repo"])==d/"repo"
          and (d/"source").read_text().strip()==expected["source"],"deployment source")
    check(p["strict_edges"] and p["isolated_logs"] and p["deadline"] is None and
          p["capacity"]==dict(gpu=1,judge=1,cores=expected["cpu_capacity"]),"registered capacity")
    check(p["gpu_after"]==expected["gpu_after"] and p["module"]==expected["module"] and
          p["wrappers"]==expected["wrappers"] and p["tasks"]==[driver.task(k,expected["jobs"][k])
          for k in expected["order"]],"task or command drift")
    fingerprint=hashlib.sha256(json.dumps(p["pins"],sort_keys=True).encode()).hexdigest()
    check(fingerprint==expected["pins_sha256"],"input file inventory")
    for k,h in p["pins"].items():
        f=d/"repo"/k
        check(f.is_relative_to(d/"repo") and f.resolve()==f and sha(f)==h,"source mismatch "+k)
    for k,h in p["wrappers"].items():
        check(k in ("py40","py42") and sha(d.parent/"next22/bin"/k)==h,"runtime wrapper")
    return len(p["pins"])


def roles():
    out={}
    names=subprocess.check_output(["tmux","list-panes","-a","-F","#{session_name} #{pane_pid} #{pane_dead}"],
                                  text=True)
    for line in names.splitlines():
        k,pid,dead=line.split()
        if dead=="0" and k.startswith("rf_") and k.endswith("02"):
            check(k not in out,"duplicate owner "+k)
            out[k]=pid
    return out


def owns(sessions,d,ship):
    key=("rf_ship_" if ship else "rf_")+d.name
    if key not in sessions:
        return False
    p=sessions[key]
    expected="rf_ship26.py" if ship else "rf_lanes.py"
    try:
        children=Path("/proc",p,"task",p,"children").read_text().split()
        for pid in [p,*children]:
            directory=Path("/proc",pid)
            if (directory/"cwd").resolve()!=(d.parent if ship else d):
                continue
            args=(directory/"cmdline").read_bytes().decode(errors="replace").split("\0")
            if any(Path(x).name==expected for x in args):
                if ship and d.name in args or not ship and "plan.json" in args and "run" in args:
                    return True
    except OSError:
        pass
    return False


def workload(names,known):
    """Registration ceilings only. Never infer distinct identities or successful outcomes from job counts."""
    counts=Counter()
    for name in names:
        for j in known[name]["jobs"].values():
            kind=j["kind"]
            cpu=j.get("cpu",False)
            n=j.get("updates",j.get("steps"))
            if cpu and kind in ("train","g1","span") and n==512:
                counts["native_512"]+=1
            elif cpu and kind in ("branch","matched") and n==32:
                counts["native_32"]+=1
            elif cpu and kind=="effect":
                counts["crossed_parents_and_ages"]+=1
            elif not cpu and kind in ("train","v3","fleet") and n==512:
                check(len(j["seeds"])==24,"full Go2 group")
                counts["gpu_24_policy_workloads"]+=len(j["rules"]) if kind=="fleet" else 1
            elif not cpu and kind=="judge":
                counts["gpu_exams"]+=1
    check(counts["gpu_exams"]==8*counts["gpu_24_policy_workloads"],"planned exam coverage")
    return dict(counts)


def collect(site):
    started=stamp()
    site=site.resolve()
    cfg=read(ROOT/"config/acceleration.json")["current"]
    known={}
    for suffix in ("26","27","28","29","30","02"):
        for f in (ROOT/"data"/("review"+suffix)).glob("*"+suffix+".json"):
            reg=read(f)
            if "task_count" in reg:
                known[f.stem]=reg
    names=status.round_names(cfg,known)
    sessions=roles()
    retired=cfg["withdrawn_20270102"]
    for k in retired:
        r=status.inspect(site/k,known[k])
        check(r["counts"]=={"waiting":r["total"]} and all(x+k not in sessions for x in ("rf_","rf_ship_")),
              "retired plan has activity")
    counts=Counter()
    batch={}
    alerts=[]
    cpu=0
    gpu=[]
    for name in names:
        d=site/name
        reg=known[name]
        n=check_plan(d,reg)
        state=status.inspect(d,reg)
        finished=state["terminal"]
        published=state["publish"].startswith("ledger:")
        owner=owns(sessions,d,False)
        release=owns(sessions,d,True)
        if not finished and not owner:
            alerts.append([name,"unverified compute owner"])
        if not published and not release:
            alerts.append([name,"unverified publication owner"])
        if state["paused"] or any(v["status"]!="pending" for v in state["external"].values()):
            alerts.append([name,"pause or fingerprint mismatch"])
        if state["counts"].get("failed",0):
            alerts.append([name,"failure"])
        closing,missing=estimate.pending_exit(d,reg,state["live"])
        if missing:
            alerts.append([name,"exited worker without matching receipt",missing])
        active=[]
        for child in state["live"]:
            if child["same_process"] is not True:
                continue
            k=child["id"]
            if reg["jobs"][k].get("cpu"):
                cpu+=reg["jobs"][k].get("cores",1)
            else:
                gpu.append([name,k])
            active.append(k)
        counts.update(state["counts"])
        batch[name]=dict(source=reg["source"],plan=reg["plan"],pins=n,counts=state["counts"],
                         terminal=finished,publication=state["publish"],compute_owner=owner,
                         publishing_owner=release,active=active,finishing=closing,
                         pending_on=sorted(state["external"]),issues=state["issues"],negative=state["negative"])
    check(sum(counts.values())==sum(known[k]["task_count"] for k in names),"registration coverage")
    if len(gpu)>1:
        alerts.append(["site","check card handoff at scan boundary"])
    disk=shutil.disk_usage(site).free
    info=subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.used,utilization.gpu",
                                  "--format=csv,noheader,nounits"],text=True).strip()
    cap=Path("/sys/fs/cgroup/cpu.max").read_text().split()
    return dict(began=started,ended=stamp(),plans=len(names),registered=sum(counts.values()),statuses=dict(counts),
                workload_ceiling=workload(names,known),
                retired_not_restarted=len(retired),pinned_paths=sum(v["pins"] for v in batch.values()),
                compute_owners=sum(v["compute_owner"] for v in batch.values()),
                publication_owners=sum(v["publishing_owner"] for v in batch.values()),
                cpu_workers=cpu,cpu_cores=int(cap[0])/int(cap[1]),device_owners=gpu,
                card_name_total_mib_used_mib_gpu_pct=info,disk_free_bytes=disk,alerts=alerts,batches=batch,
                note="A read-only scan, not a simultaneous sample. Terminal, quality and publication are separate.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    opts=p.parse_args()
    print(json.dumps(collect(opts.root),sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2))
