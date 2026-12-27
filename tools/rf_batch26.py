"""One immutable deployment per D54 development batch. No timer-based admission."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO/"scripts"), str(REPO/"tools")]
from tools.rf_pool import read, sha, check, write, release
from tools.rf_reconcile26 import GPU, CPU, SCALE


def base(root):
    return root.parent


def pin(root):
    """Executable Python, model constants, CUDA sources and the actual interpreter wrappers."""
    files = [p for sub in ("scripts", "tools", "robofidelity") for p in (REPO/sub).rglob("*")
             if p.suffix in (".py", ".cu", ".cpp", ".h", ".c")]
    files += [REPO/"data/restart_cross/evaluation-repair.json", REPO/"data/cross22/models/manifest.json",
              REPO/"studies/adaptive/collect.py", REPO/"data/sources.json", REPO/"data/bundles.json",
              REPO/"experiments/terrain_memory/p02x/rigid.json"]
    files.extend(p for p in (REPO/"data/hand26").rglob("*") if p.is_file())
    items = {f.relative_to(REPO).as_posix(): sha(f) for f in files}
    bins = {k: sha(base(root)/"next22/bin"/k) for k in ("py40", "py42")}
    return items, bins


def prior(root):
    for sub, name, version, n in (("long23","plan",GPU,550), ("long23cpu","cpu",CPU,48),
                                  ("scale23","plan",SCALE,36)):
        path = base(root) / sub
        end = read(path/"lanes-complete.json")
        check(sha(path/(name+".json")) == end["plan"] == version and len(end["states"]) == n
              and set(end["states"].values()) == {"done"}, "unverified original handoff")


def task(k, job):
    cpu = job.get("cpu",False)
    lane = "cpu" if cpu else "gpu"
    row = dict(id=k, lane=lane, asks=k, stage=job["kind"], alone=not cpu, cores=job.get("cores",1),
                needs=job.get("needs",[]), after=job.get("after",[]), tries=1,
                run=["{root}/../next22/bin/"+job.get("python","py42"),"-B","-u",
                     "{repo}/tools/rf_batch26.py","run","{root}",k],
                done="receipts/"+k+".json", ok=[["eligible","==",True]])
    if "hold" in job:
        row["hold"]=job["hold"]
    return row


def design(root, jobs, module, pins, bins, source, cores, upstream):
    check(len(jobs) and all(k.replace("-","").replace("_","").isalnum() for k in jobs), "job names")
    plan = dict(schema="rf.lanes.v1", module=module, root=str(root), repo=str(REPO), source=source,
                capacity=dict(gpu=1,judge=1,cores=cores), strict_edges=True, isolated_logs=True,
                deadline=None, min_free_gib=55, gpu_idle_mib=512, env=dict(CODEX_HOOK="0"),
                pins=pins, wrappers=bins, jobs=jobs, tasks=[task(k,j) for k,j in jobs.items()],
                gpu_after=[f"../{upstream[0]}/lanes-complete.json#plan","==",upstream[1]])
    return plan


def create(root, module, source, upstream="scale23", cores=12):
    check(root == REPO.parent and not (root/"plan.json").exists(), "fresh separate deployment required")
    prior(root)
    check(len(source)==40 and all(c in "0123456789abcdef" for c in source), "git revision")
    mod = importlib.import_module("tools."+module)
    pins, bins = pin(root)
    previous = base(root)/upstream/"plan.json"
    check(upstream.isalnum() and previous.is_file(), "upstream")
    jobs = mod.jobs(root)
    check(1 <= int(cores) <= 20, "D54 CPU capacity")
    p = design(root,jobs,module,pins,bins,source,int(cores),(upstream,sha(previous)))
    write(root/"plan.json",p)
    stamp = dict(plan=sha(root/"plan.json"), module=module, source=source, deadline=None,
                 task_count=len(jobs), order=list(jobs), jobs=jobs, cpu_capacity=int(cores),
                 pins_sha256=hashlib.sha256(json.dumps(pins,sort_keys=True).encode()).hexdigest(),
                 wrappers=bins, gpu_after=p["gpu_after"])
    write(root/"registration.json",stamp)
    print(stamp["plan"], len(jobs), flush=True)


def receipt(key, h, job, started, ended, duration, row):
    """Reserve the outer elapsed time and identity fields for the task owner."""
    meta = dict(id=key, plan=h, job=job, started=started, ended=ended, seconds=duration)
    check(not (meta.keys() & row.keys()), "reserved receipt fields: "+str(sorted(meta.keys() & row.keys())))
    check(isinstance(row["eligible"], bool), "explicit result required")
    return {**meta, **row}


def execute(root, key):
    check(__debug__ and os.getenv("CODEX_HOOK") == "0", "isolation")
    plan = read(root/"plan.json")
    h = sha(root/"plan.json")
    check(h == read(root/"registration.json")["plan"] and plan["deadline"] is None and
          str(REPO) == plan["repo"] and str(root) == plan["root"], "plan identity")
    job = plan["jobs"][key]
    out = root/"receipts"/(key+".json")
    check(not out.exists(), "existing receipt")
    py = job.get("python","py42")
    check(sha(base(root)/"next22/bin"/py) == plan["wrappers"][py], "wrapper")
    if job.get("cpu"):
        check(os.getenv("CUDA_VISIBLE_DEVICES") == "-1", "CPU only")
    else:
        release(base(root)/"next22/device")
        ref,_,val = plan["gpu_after"]
        check(read(root/ref.split("#")[0])["plan"] == val, "handoff")
    if "hold" in job:
        filename,op,val=job["hold"]
        file,field=filename.split("#")
        check(op=="==" and read(root/file)[field]==val, "dependency fingerprint")
    for name in job.get("needs", []):
        r = read(root/"receipts"/(name+".json"))
        check(r["id"] == name and r["plan"] == h and r["eligible"], "upstream receipt")
    folder = root/"runs"/key
    folder.mkdir(parents=True, exist_ok=False)
    module = importlib.import_module("tools."+plan["module"])
    started, tic = time.time(), time.perf_counter()
    row = module.measure(root, folder, job)
    write(out, receipt(key, h, job, started, time.time(), time.perf_counter()-tic, row))
    print(key, row["eligible"], sha(out),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("op", choices=["create","run"])
    p.add_argument("root",type=Path)
    p.add_argument("args",nargs="+")
    a=p.parse_args()
    (create if a.op=="create" else execute)(a.root.resolve(),*a.args)
