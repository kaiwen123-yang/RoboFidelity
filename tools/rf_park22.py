"""Park only verified D54 queue owners at completed Go2 boundaries. Never signal workers."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import select
import signal
import time

OWNERS = {
    "behave18": ("rf_behavior_restore.py", ["resume"]),
    "balance20": ("rf_balance_campaign.py", ["run"]),
    "fuse20": ("rf_fuse_queue.py", []),
    "cost21": ("rf_cost_queue.py", []),
    "impact21": ("rf_impact_queue.py", []),
    "blend21": ("rf_blend_queue.py", []),
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load(p):
    return json.loads(p.read_bytes())


def write(p, obj):
    tmp=p.with_suffix(".new")
    tmp.write_text(json.dumps(obj,sort_keys=True,indent=2)+"\n")
    tmp.replace(p)


def lookup(base, name):
    expected, args=OWNERS[name]
    found=[]
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd=(p/"cmdline").read_bytes().decode().strip("\0").split("\0")
            if len(cmd)<4 or not Path(cmd[0]).name.startswith("python"):continue
            if cmd[1:3]!=["-B","-u"]:continue
            if cmd[4:]!=[str(base/name),*args]:continue
            if ((p/"cwd").resolve()/cmd[3]).resolve()!=base/"repo/tools"/expected:continue
            found.append(dict(pid=int(p.name),born=stat(p)[19],program=expected))
        except (OSError,UnicodeError,IndexError):continue
    check(len(found)==1, (name,found))
    return found[0]


def stat(p):
    return (p/"stat").read_text().rpartition(")")[2].split()


def owner(x):
    p=Path("/proc")/str(x["pid"])
    check(stat(p)[19]==x["born"],"owner changed")
    return p


def children(x):
    p=owner(x)
    return (p/"task"/p.name/"children").read_text().split()


def pause(x):
    if hasattr(os,"pidfd_open") and hasattr(signal,"pidfd_send_signal"):
        fd=os.pidfd_open(x["pid"])
        stop=lambda:signal.pidfd_send_signal(fd,signal.SIGSTOP)
    else:
        # Some Python builds omit pidfd_open despite Linux and libc support.
        libc=ctypes.CDLL(None,use_errno=True)
        check(os.uname().machine=="x86_64","unsupported architecture")
        fd=libc.syscall(434,x["pid"],0)
        check(fd>=0,("pidfd_open",ctypes.get_errno()))
        def stop():
            check(libc.syscall(424,fd,signal.SIGSTOP,None,0)==0,("pidfd_send_signal",ctypes.get_errno()))
    try:
        p=owner(x)
        if stat(p)[0]!="T":
            stop()
        while stat(p)[0]!="T":time.sleep(.002)
        check(not children(x),"boundary raced a new worker, manual review needed")
    finally:os.close(fd)


def poll_targets(base):
    return {"behave18":base/"behave18/analysis/c04-L_guard.json",
            "balance20":base/"balance20/checks/b01-high.json"}


def validate(base):
    check(load(base/"behave18/plan/c04.json")["arms"][-1]=="L_guard","c04 tail")
    jobs=load(base/"balance20/design.json")["order"]
    check(jobs[17:19]==["b01-high","b02-high"],"b01 tail")
    for key,n in (("cost21",64),("fuse20",38)):
        check(len(list((base/key/"done").glob("s?-*.json")))==n and
              (base/key/"results/selection.json").is_file(),"unconfirmed screen")
    for key in ("fuse20","cost21","impact21","blend21"):
        check(not list((base/key/"run").glob("q*-*")),"unplanned long run")


def run(base,apply):
    base=base.resolve(strict=True)
    check(base.name=="robofidelity-20261217" and os.getenv("CODEX_HOOK")=="0","D54 only")
    dest=base/"next22"/"handoff"
    import fcntl
    if apply:
        dest.mkdir(parents=True,exist_ok=True)
        lock=(dest/"lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    validate(base)
    owners={k:lookup(base,k) for k in OWNERS}
    print("owner, workers",[(k,x,children(x)) for k,x in owners.items()],flush=True)
    targets=poll_targets(base)
    if (dest/"targets.json").exists():
        memo=load(dest/"targets.json")
        check(owners==memo["owners"],"stale handoff")
        targets["impact21"]=base/memo["impact"]
    else:
        jobs=load(base/"impact21/plan.json")["order"]
        left=[k for k in jobs if not (base/"impact21/done"/(k+".json")).exists()]
        check(left and left[0].startswith("s"),"missing active screen")
        targets["impact21"]=base/"impact21/done"/(left[0]+".json")
    print("boundaries",targets,flush=True)
    if not apply:return
    write(dest/"targets.json",dict(owners=owners,impact=str(targets["impact21"].relative_to(base))))
    libc=ctypes.CDLL(None,use_errno=True)
    fd=libc.inotify_init1(os.O_NONBLOCK)
    check(fd>=0,"inotify")
    for p in targets.values():
        check(libc.inotify_add_watch(fd,os.fsencode(p.parent),0x80|0x08)>=0,"watch")
    pending=set(owners)
    while pending:
        for n in sorted(pending):
            if n in targets and not targets[n].is_file():continue
            x=owners[n]
            if n not in targets:check(not children(x),"unexpected worker")
            pause(x)
            proof=dict(**x,parked=True,when=time.time(),reason=str(targets[n].relative_to(base)) if n in targets else "waiting")
            if not (dest/(n+".json")).exists():write(dest/(n+".json"),proof)
            print("parked",n,x["pid"],flush=True)
            pending.remove(n)
        if pending:
            if select.select([fd],[],[],8)[0]:os.read(fd,65536)
    validate(base)
    for n,x in owners.items():
        check(stat(owner(x))[0]=="T" and not children(x),"unexpected resume")
    for n,amount,beyond in (("behave18",44,"c05-*"),("balance20",18,"b02-*")):
        p=base/n
        files=list((p/"analysis").glob("*.json"))
        check(len(files)==amount and not list((p/"run").glob(beyond)),"boundary")
        for f in files:
            a=load(f)
            check(len(a["scores"])==8 and "512" in a["scores"],"evaluation incomplete")
    write(dest/"ready.json",dict(ready=True,owners=owners,at=time.time(),scope="compute released, publishers independent"))
    print("handoff ready",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("--apply",action="store_true")
    a=p.parse_args()
    run(a.base,a.apply)
