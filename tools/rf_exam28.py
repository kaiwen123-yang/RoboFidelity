"""Re-evaluate all 40 cohorts with the public group-prefix method. No change to old times."""
from pathlib import Path
import sys
import time
from unittest.mock import patch
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from tools import rf_prefix27 as prefix, rf_worker23, rf_wide_eval
from tools.rf_pool import sha, check, read, write

ARMS = {"joint":("full27","priced"), "B1":("anchor27","B1"), "fixed":("long26","graph-2-2"),
        "cycle":("full27","periodic"), "B0":("single27","B0")}
STEPS = (512,448,384,320,256,192,128,64)


def design():
    plan = {"verify":dict(cpu=True,kind="verify",python="py40")}
    for i,u in enumerate(STEPS):
        for j,arm in enumerate(ARMS):
            modes = ("group","full") if (i+j)%2==0 else ("full","group")
            for mode in modes if u>=448 else ("group",):
                plan[f"{arm}-{u}-{mode}"]=dict(kind="exam",arm=arm,step=u,mode=mode,python="py40",needs=["verify"])
    plan["report"]=dict(kind="report",python="py40",cpu=True,after=list(plan))
    return plan


def source(root, job):
    name, arm=ARMS[job["arm"]]
    p=root.parent/name
    u=job["step"]
    raw=p/f"runs/{arm}-u{u}"/("scores-rows.json" if name=="full27" else "group0-rows.json")
    return p,arm,raw


def jobs(root):
    out=design()
    for job in out.values():
        if job["kind"]!="exam":
            continue
        p,arm,raw=source(root,job)
        reg=read(p/"upload/verified.json")
        check(reg["plan"]==sha(p/"plan.json")==read(p/"lanes-complete.json")["plan"]
              and reg["members"]==sha(p/"upload/members.json"),"source ledger")
        job["original"]=sha(raw)
        check(job["original"]==read(p/"upload/members.json")[raw.relative_to(p).as_posix()]["sha256"],"raw input")
        job["plan_source"]=reg["plan"]
    return out


def compare(old,new):
    check(len(old)==len(new)==72 and old[0].keys()==new[0].keys(),"raw rows")
    keys=[(r["seed"],r["update"],r["panel"]) for r in old]
    check(len(set(keys))==72 and keys==[(r["seed"],r["update"],r["panel"]) for r in new],"panel order")
    diffs=[dict(key=keys[i],fields=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k)))
           for i,(a,b) in enumerate(zip(old,new)) if a!=b]
    return dict(eligible=not diffs,matched=72-len(diffs),first=diffs[:1])


def measure(root,folder,job):
    if job["kind"]=="verify":
        return dict(eligible=True, schedule=prefix.verify_inputs())
    if job["kind"]=="report":
        rows={}
        states={k:read(root/f"state/{k}.json")["state"] for k in job["after"]}
        for k,s in states.items():
            if s not in ("done","negative") or k=="verify":
                continue
            v=read(root/f"receipts/{k}.json")
            check(v["plan"]==sha(root/"plan.json") and v["id"]==k,"identity")
            rows[k]={p:v[p] for p in ("matched","first","process_s","loop_s","eligible")}
        paired={}
        for arm in ARMS:
            for u in (448,512):
                key=f"{arm}-{u}"
                x,y=[rows.get(key+"-"+m) for m in ("full","group")]
                if x and y and x["eligible"] and y["eligible"]:
                    paired[key]=1-y["process_s"]/x["process_s"]
        result=dict(eligible=set(states.values())=={"done"} and len(paired)==10,
                    savings=paired,states=states,measures=rows,scope="Evaluation only, historical delivery unchanged")
        write(folder/"comparison.json",result)
        return result
    p,arm,raw=source(root,job)
    check(job["original"]==sha(raw) and sha(p/"plan.json")==job["plan_source"],"reference drift")
    reference=read(raw)
    pairs=[(s,job["step"]) for s in range(2319025,2319049)]
    path=folder/"score.json"
    loader=rf_wide_eval.policies if p.name=="full27" else rf_worker23.policies
    tic=time.perf_counter()
    with patch.object(rf_worker23,"policies",loader):
        prefix.launch(p/"runs"/arm/"workers",path,pairs,job["mode"])
    elapsed=time.perf_counter()-tic
    result=read(path)
    original=folder/"score-rows.json"
    actual=read(original)
    check(sha(original)==result["raw"] and result["judge"]==rf_wide_eval.PIN and
          reference["matrix"]==actual["matrix"] and result["physics_ms"]==.2 and
          actual["physics_steps"]==prefix.book.budget(job["mode"])["microsteps"],"frozen evaluation")
    return dict(**compare(reference["rows"],actual["rows"]),process_s=elapsed,loop_s=result["loop_s"],
                raw=result["raw"],microsteps=actual["physics_steps"])
