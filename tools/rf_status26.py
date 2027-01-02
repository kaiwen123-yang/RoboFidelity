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


def round_names(current,known):
    """Check the active handoff graph against immutable plans, including CPU-only readers."""
    plan=current["execution_20270102"]
    device=plan["gpu_order"]
    cpu=plan["cpu_after"]
    names=device+list(cpu)
    retired=current.get("withdrawn_20270102",{})
    require(plan["deadline"] is None and plan["formal"] is False,"development scope")
    require(len(set(names))==len(names) and set(names)=={k for k in current["keep_queues"] if k.endswith("02")}
            and set(names)<=known.keys() and not set(names)&retired.keys(),"active coverage")
    require(set(retired.values())<=set(names) and set(retired)<=known.keys(),"withdrawal reference")
    prior=plan["gpu_after"]
    for name in names:
        reg=known[name]
        row=current["registered"][name]
        parent=prior if name in device else cpu[name]
        required=[f"../{parent}/lanes-complete.json#plan","==",known[parent]["plan"]]
        require(reg["gpu_after"]==required and reg["deadline"] is None and row["after"]==parent
                and reg["cpu_capacity"]==row["max_workers"] and row["formal"] is False,
                "upstream or capacity "+name)
        jobs=reg["jobs"]
        all_cpu=all(j.get("cpu") for j in jobs.values())
        require(all_cpu==(name in cpu)==(row["device"]=="CPU"),"hardware "+name)
        if all_cpu and name=="film02":
            # The CPU renderer uses only previously completed 512-update checkpoints.
            # Its registration stamp points at isolate02 but no task waited for its terminal.
            require("render" in jobs and not any("hold" in j for j in jobs.values()),"film input scope")
        elif all_cpu:
            require(required in [j.get("hold") for j in jobs.values()],"missing CPU handoff "+name)
        else:
            prior=name
        for j in jobs.values():
            if "hold" in j:
                path,op,h=j["hold"]
                source=path.split("/")[1]
                require(source in known and source not in retired and
                        path==f"../{source}/lanes-complete.json#plan" and op=="==" and
                        h==known[source]["plan"],"unbound input "+name)
    return names


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("names",nargs="*")
    p.add_argument("--registry",type=Path)
    p.add_argument("--json",action="store_true")
    scope=p.add_mutually_exclusive_group()
    scope.add_argument("--current",action="store_true",help="show current device, CPU and report plans in handoff order")
    scope.add_argument("--round02",action="store_true",help="only the effective January 2 registrations, in handoff order")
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
    current=read(DEFAULT.parents[1]/"config/acceleration.json")["current"] if not a.registry else {}
    retired=current.get("withdrawn_20270102",{})
    if a.round02:
        require(not a.names and not a.registry,"use round02 with the worktree ledger only")
        names=round_names(current,known)
    if a.current:
        require(not a.names and not a.registry, "current uses the main worktree registration index")
        config=current["execution_20261227"]
        replacements={k:row["superseded_by"] for k,row in current["registered"].items()
                      if row.get("superseded_by")}
        require(all(k in known and v in known and k!=v for k,v in replacements.items()),"unknown replacement")
        names=[*config["gpu_order"], *config["cpu_main_order"], *config["cpu_parallel"], config["reporter"]]
        names.extend(k for k in known if k.endswith(("28","29","30")))
        names.extend(round_names(current,known))
        require(len(set(names))==len(names) and set(names)<=known.keys(), "incomplete handoff map")
    require(bool(names),"no deployed registrations found")
    report={}
    for name in names:
        try:
            report[name]=inspect(a.root/name,known[name])
            if name in retired:
                require(report[name]["counts"]=={"waiting":report[name]["total"]} and
                        report[name]["publish"]=="pending","withdrawn batch has work")
                report[name]["withdrawn_before_start"]=retired[name]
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
            if "withdrawn_before_start" in r:
                print(name,"withdrawn before start, use",r["withdrawn_before_start"])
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
            if (a.current or a.round02) and r["live"]:
                keys=[x["id"] for x in r["live"]]
                print("    active",", ".join(keys[:3]),"... " if len(keys)>3 else "")
                for proc in r["live"]:
                    if proc["same_process"] is False:
                        print("    CHECK PID",proc["id"],proc["pid"])
            if a.current or a.round02:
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
