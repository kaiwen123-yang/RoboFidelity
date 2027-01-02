"""Read the D54 development ledger once. This tool never starts, stops or retries a job."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

DEFAULT=Path(__file__).resolve().parents[1]/"data/review26"
TERMINAL=("done","negative","failed","blocked","skipped")


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def require(ok,why):
    if not ok:
        raise ValueError(why)


def observed_pid(ref):
    if sys.platform!="linux":
        return None
    stat=Path("/proc")/str(int(ref["pid"]))/"stat"
    try:
        fields=stat.read_text().rpartition(")")[2].split()
        return fields[0] not in ("X","Z") and fields[19]==str(ref["born"])
    except OSError:
        return False


def pending_inputs(root, p, waiting):
    """Report signed external handoffs without inferring human approval from a missing receipt."""
    conditions = {}
    for task in p["tasks"]:
        if task["id"] not in waiting:
            continue
        for gate in (task.get("hold"), p["gpu_after"] if task.get("lane") == "gpu" else None):
            if gate is None:
                continue
            ref, op, wanted = gate
            if not ref.endswith("/lanes-complete.json#plan") or op != "==":
                continue
            path = root/ref.split("#")[0]
            name = path.parent.name
            if name in conditions:
                require(conditions[name]["expected"] == wanted, "contradictory handoff")
                continue
            result = "pending"
            if path.is_file():
                result = "matched" if read(path)["plan"] == wanted else "mismatch"
            conditions[name] = dict(expected=wanted, status=result)
    return {k:v for k,v in conditions.items() if v["status"]!="matched"}


def inspect(root,expected):
    stamp=read(root/"registration.json")
    h=sha(root/"plan.json")
    p=read(root/"plan.json")
    require(stamp["plan"]==h==expected["plan"] and expected==stamp,"registration drift")
    require(stamp["source"]==p["source"] and stamp["jobs"]==p["jobs"] and p["deadline"] is None,"scope drift")
    require([x["id"] for x in p["tasks"]]==stamp["order"],"order drift")
    endfile=root/"lanes-complete.json"
    terminal=read(endfile) if endfile.is_file() else None
    if terminal:
        require(terminal["plan"]==h and terminal["states"].keys()==p["jobs"].keys(),"termination")
    counts=Counter()
    live,issues,negative=[],[],[]
    waiting=set()
    for task in p["tasks"]:
        key=task["id"]
        f=root/"state"/(key+".json")
        state=read(f) if f.is_file() else dict(state="waiting")
        status=state["state"]
        counts[status]+=1
        if terminal:
            require(status in TERMINAL and status==terminal["states"][key],"state changed "+key)
        if status in ("done","negative"):
            receipt=read(root/task["done"])
            require(receipt["id"]==key and receipt["plan"]==h and receipt["job"]==p["jobs"][key],
                    "mismatched receipt "+key)
            require(receipt["eligible"]==(status=="done"),"verdict changed "+key)
            if status=="negative":
                negative.append(key)
        elif status=="running":
            live.append(dict(id=key,pid=state["pid"],same_process=observed_pid(state)))
        elif status in ("failed","blocked","skipped"):
            issues.append([key,status])
        else:
            require(status=="waiting","unexpected state "+status)
            waiting.add(key)
    db=root/"upload/verified.json"
    stat=root/"upload/status.json"
    publication=read(stat).get("state") if stat.exists() else "pending"
    if db.exists():
        r=read(db)
        require(r["plan"]==h and sha(root/"upload/members.json")==r["members"] and terminal,
                "publication identity")
        publication="ledger:"+str(r["id"])
    gate=p["gpu_after"]
    path,field=gate[0].split("#")
    upstream=(root/path)
    return dict(plan=h,source=p["source"],total=len(p["tasks"]),counts=dict(counts),live=live,
                issues=issues,negative=negative,terminal=terminal["at"] if terminal else None,
                paused=(root/"PAUSE").exists(),publish=publication,external=pending_inputs(root,p,waiting),
                device_upstream=read(upstream)[field]==gate[2] if upstream.is_file() else None)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("names",nargs="*")
    p.add_argument("--registry",type=Path)
    p.add_argument("--json",action="store_true")
    p.add_argument("--current",action="store_true",help="show current device, CPU and report plans in handoff order")
    a=p.parse_args()
    suffixes=("26","27","28","29","30","02")
    registries = [a.registry] if a.registry else [DEFAULT.with_name("review"+k) for k in suffixes]
    known = {}
    for registry in registries:
        for f in sorted(f for f in registry.glob("*.json") if f.stem.endswith(suffixes)):
            reg = read(f)
            if "task_count" in reg:
                require(f.stem not in known, "duplicate batch name")
                known[f.stem] = reg
    names=a.names or list(known)
    replacements={}
    if a.current:
        require(not a.names and not a.registry, "current uses the main worktree registration index")
        current=read(DEFAULT.parents[1]/"config/acceleration.json")["current"]
        config=current["execution_20261227"]
        replacements={k:row["superseded_by"] for k,row in current["registered"].items()
                      if row.get("superseded_by")}
        require(all(k in known and v in known and k!=v for k,v in replacements.items()),"unknown replacement")
        names=[*config["gpu_order"], *config["cpu_main_order"], *config["cpu_parallel"], config["reporter"]]
        names.extend(k for k in known if k.endswith(("28","29","30")))
        names.extend(k for k in current["keep_queues"] if k.endswith("02"))
        require(len(set(names))==len(names) and set(names)<=known.keys(), "incomplete handoff map")
    require(bool(names),"no deployed registrations found")
    report={}
    for name in names:
        try:
            report[name]=inspect(a.root/name,known[name])
            if name in replacements:
                report[name]["superseded_by"]=replacements[name]
        except (KeyError,ValueError,OSError) as exc:
            report[name]=dict(error=str(exc))
    if a.json:
        print(json.dumps(report,sort_keys=True,indent=2))
    else:
        print("batch             plan          total done neg fail block skip run wait publication")
        for name,r in report.items():
            if "error" in r:
                print(name,"ERROR",r["error"])
                continue
            fields=[r["counts"].get(k,0) for k in (*TERMINAL,"running","waiting")]
            print(f"{name:<17} {r['plan'][:12]} {r['total']:5d}"," ".join(f"{v:4d}" for v in fields),r["publish"])
            if "superseded_by" in r:
                print("    superseded by",r["superseded_by"],"for training (original record preserved)")
            blocked=0
            for k,why in r["issues"]:
                if "superseded_by" in r and why=="blocked":
                    blocked+=1
                    continue
                print("   ",k,why)
            if blocked:
                print("   ",blocked,"blocked dependencies detailed in --json")
            for k in r["negative"]:
                print("   ",k,"negative")
            if a.current and r["live"]:
                keys=[x["id"] for x in r["live"]]
                print("    active",", ".join(keys[:3]),"... " if len(keys)>3 else "")
                for proc in r["live"]:
                    if proc["same_process"] is False:
                        print("    CHECK PID",proc["id"],proc["pid"])
            if a.current:
                for status,meaning in (("pending","awaiting signed terminal record"), ("mismatch","CHECK PLAN")):
                    names=[k for k,x in r["external"].items() if x["status"] == status]
                    if names:
                        print("   ",meaning,", ".join(names))
            if r["paused"]:
                print("    PAUSE")
    if any("error" in v for v in report.values()):
        raise SystemExit(2)


if __name__=="__main__":
    main()
