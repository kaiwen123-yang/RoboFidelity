"""Execute a single registered device measurement and bind the observed wall time to its evidence."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import time

REPO=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(REPO))
from robofidelity import next22 as rules


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def write(f,row):
    f.parent.mkdir(parents=True,exist_ok=True)
    tmp=f.with_suffix(".pending")
    tmp.write_text(json.dumps(row,sort_keys=True,allow_nan=False)+"\n")
    tmp.replace(f)


def check(ok,why):
    if not ok:raise ValueError(why)


def release(root):
    receipt=read(root.parent/"handoff/ready.json")
    check(receipt["ready"] and len(receipt["owners"])==6,"incomplete handoff")
    for x in receipt["owners"].values():
        stat=(Path("/proc")/str(x["pid"])/"stat").read_text().rpartition(")")[2].split()
        check(stat[0]=="T" and stat[19]==x["born"],"changed queue state")
    busy=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    check(not busy.strip(),"foreign device process")


def training(root,job):
    folder=root/job["output"]
    done=read(folder/"complete.json")
    started=read(folder/"run.json")
    check(done["run"]==sha(folder/"run.json") and done["blocks"]==sha(folder/"blocks.jsonl"),"run binding")
    check(done["updates"]==job["updates"] and started["worlds"]==job["width"]*512,"work")
    check(started["versions"][:2]==[job["version"]]*2,"engine mismatch")
    check(set(map(int,done["learners"]))==set(job["seeds"]),"incomplete learner set")
    for s,z in done["learners"].items():
        f=folder/s/f"update-{job['updates']:06d}.pt"
        check(z["update"]==job["updates"] and sha(f)==z["checkpoint"]["sha256"],"checkpoint clock")
    return dict(passed=True,trained=len(done["learners"]),updates=job["updates"],
                loop_s=done["loop_s"],peak_mib=done["peak_mib"],resumed=done["resumed"],
                flags={k:sum(z["totals"][k] for z in done["learners"].values())
                       for k in ("falls","joint_limits","warned")},single_kernel=started["single_kernel_solve"])


def one(root,key):
    plan=read(root/"plan.json")
    job=plan["jobs"][key]
    check(plan["long"] is False and job.get("updates",0)<=128,"long runs disabled")
    cmd=[str(root.parent/"bin"/job["python"]),"-B","-u",str(REPO/"tools"/job["exe"])]
    args=[s.replace("{D}",str(root)).replace("{W}",str(root.parent)) for s in job["args"]]
    file=root/job["evidence"]
    check(not file.exists(),"unverified prior evidence, inspect manually")
    if job["kind"] in ("check","judge"):file.parent.mkdir(parents=True,exist_ok=True)
    check(plan["wrappers"][job["python"]]==sha(root.parent/"bin"/job["python"]),"runtime drift")
    check(sha(root.parent/"cpu.json")==plan["cpu"] and read(root.parent/"gates/bridge.json")==plan["bridge"],"input drift")
    if job["kind"]=="judge":
        freeze=root.parent/"gates/r2.json"
        check(read(freeze)["frozen"] and read(freeze)["complete"],"prediction not frozen")
    release(root)
    start=time.time()
    clock=time.monotonic()
    child=subprocess.run(cmd+args,check=False)
    elapsed=time.monotonic()-clock
    timer=dict(id=key,seconds=elapsed,at=start,end=time.time(),rc=child.returncode)
    write(root/"clocks"/(key+".json"),timer)
    check(child.returncode==0,"worker failed")
    check(file.is_file(),"no evidence")
    d=read(file)
    kind=job["kind"]
    if kind=="train":
        result=training(root,job)
    elif kind=="judge":
        pairs=[(z["seed"],z["update"]) for z in d["rows"]]
        check(len(pairs)==8 and set(pairs)=={(s,job["at"]) for s in job["seeds"]},"E12 coverage")
        check(d["physics_ms"]==.2 and d["mjwarp"]=="4.0.0","judge version")
        for z in d["rows"]:
            f=root/job["model"]/str(z["seed"])/f"update-{z['update']:06d}.pt"
            check(z["checkpoint"]==sha(f),"judged checkpoint")
        result=dict(passed=True,strict=sum(z["strict"] for z in d["rows"]),falls=sum(z["fall"] for z in d["rows"]),
                    forecast=sha(freeze))
    elif kind=="refill":
        original=read(root/job["baseline"]/"complete.json")["learners"]
        diff=[]
        for s in sorted(original):
            a,b=[group[s]["checkpoint"]["identity"] for group in (original,d["learners"])]
            diff.extend((s,k) for k in a if a[k]!=b[k])
        result=dict(passed=not diff,first=diff[:1],errors=len(diff),retained=len(original))
    else:
        result=dict(passed=bool(d["passed"]))
    result.update(timer,evidence=sha(file),plan=sha(root/"plan.json"),kind=kind)
    write(root/"receipts"/(key+".json"),result)
    print(result,flush=True)


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and __debug__,"scope")
    one(Path(sys.argv[1]),sys.argv[2])
