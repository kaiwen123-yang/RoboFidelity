"""Equal-judgement E12 device comparison, scheduled only after the original independent denominator."""
from pathlib import Path
import os
import subprocess
import sys
import time
from functools import partial
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import prefix27 as book, fork27
from tools import rf_e26 as baseline
from tools.rf_pool import read,write,check,sha
from tools.rf_reconcile26 import GPU

PINS={
    "scripts/p03/cmd_eval.py":"036cc02b002ee186ba0083e9bb4d46666594618218715c5fc430fac729a14171",
    "scripts/p04/e12_eval.py":"143071c34aaadb957be0112f53e9223ada4b262f1f7c2f424a5df1b73644ce45",
    "scripts/p03/cmd_bandwidth.py":"021e131d03e024a1aeacada1e741d541a2fa369f1b9ad1a1b83a1e77543ef251",
    "scripts/p03/cmd_common.py":"4d9aa4aae22fa7b56c37977d738fbc5f909af815e65c012e983d04cca5af78ff",
    "tools/rf_e26.py":"20b4a9680f97719acae99d867380474fd4119367bf0f28c9f02e10a5efb1d3a9",
    "tools/rf_long_eval.py":"1010cd55e974853a563046748e79899ebe32dfb122f5554c30ab2df97dbc3184",
    "data/restart_cross/evaluation-repair.json":"6f54073a651520e90e6a49d1e44e4cccdd36471e4edf911f78abf9ff85d96894",
}


def verify_inputs():
    from p03 import cmd_eval
    from p04.e12_eval import schedule
    check(all(sha(ROOT/k)==v for k,v in PINS.items()), "frozen evaluator")
    with patch.object(cmd_eval,"PLAN",ROOT/"data/restart_cross"):
        return book.audit({k:schedule(k) for k in book.PANELS})


def jobs(root):
    original=baseline.jobs(root)
    tasks=dict(schedule=dict(kind="schedule",cpu=True,python="py40"))
    for b in (1,2):
        source=original[f"judge-{b}-captured"]
        for scheme in book.MODES if b==1 else book.MODES[::-1]:
            tasks[f"eval-{b}-{scheme}"]=dict(**source,scheme=scheme,needs=["schedule"])
    tasks["report"]=dict(kind="report",cpu=True,python="py40",after=list(tasks))
    return tasks


def select(receipts):
    valid={}
    times={}
    why={}
    for mode in book.MODES:
        entries=[receipts.get(f"eval-{b}-{mode}") for b in (1,2)]
        valid[mode]=all(r and r["eligible"] and r["matched"]==72 and not r["first"] for r in entries)
        if valid[mode]:
            times[mode]=[r["process_s"] for r in entries]
            check(min(times[mode])>0,"process duration")
        else:
            why[mode]="absent or unequal to original panels"
    fastest=None
    savings={}
    if valid["full"]:
        fastest="full"
        accepted=[]
        for name in ("head","group"):
            if not valid[name]:
                continue
            savings[name]=[1-t/f for t,f in zip(times[name],times["full"])]
            if all(t<.95*f for t,f in zip(times[name],times["full"])):
                accepted.append(name)
            else:
                why[name]="not over 5% faster in both orders"
        if accepted:
            fastest=min(accepted,key=lambda k:sum(times[k]))
    return dict(eligible=fastest in ("head","group"),choice=fastest,
                matched_both=valid,process_s=times,savings=savings,excluded=why,
                scope="Two actor sets, 24 per set. Evaluation only. Not a delivery speedup.")


def launch(run,out,pairs,scheme):
    from tools import rf_long_eval as ev
    check(scheme in book.MODES,"scheme")
    if scheme=="full":
        baseline.process(run,out,pairs,"captured")
        return
    detail={}
    # Change only the simulation layout. The loader, actor loops, recorder channels, compact scorer,
    # native hashes, reduction, safety checks and exact comparison are those of the reference.
    def bind(path,d):
        if path==out.with_name(out.stem+"-rows.json"):
            check(d["worlds"]==27648 and d["physics_steps"]==1658880000,"logical workload")
            check(detail["world_actions"]==book.budget(scheme)["work"],"measured physical work")
            d=dict(d,logical_physics_steps=d["physics_steps"],physics_steps=detail["world_actions"]*100,
                   execution=scheme,physical=detail)
        else:
            check(path==out,"unexpected write")
            d=dict(d,execution=scheme,fork_code=sha(Path(fork27.__file__)),dispatch=sha(Path(__file__)))
        write(path,d)
    with patch.object(ev,"rollout",partial(fork27.rollout,scheme,detail)),patch.object(baseline,"write",bind):
        baseline.process(run,out,pairs,"captured")


def measure(root,folder,job):
    if job["kind"]=="schedule":
        return dict(eligible=True,verified=verify_inputs(),pins=PINS)
    if job["kind"]=="report":
        rows={}
        states={}
        for k in job["after"]:
            if not k.startswith("eval-"):
                continue
            status=read(root/"state"/(k+".json"))["state"]
            states[k]=status
            if status in ("done","negative"):
                r=read(root/"receipts"/(k+".json"))
                check(r["plan"]==sha(root/"plan.json") and r["id"]==k and r["eligible"]==(status=="done"),
                      "verdict")
                rows[k]=r
        z=select(rows)
        write(folder/"comparison.json",dict(**z,states=states))
        return dict(**z,states=states)
    old=root.parent/"long23"
    parent=job["parent"]
    source=old/"receipts"/(parent+".json")
    check(sha(source)==job["train"] and read(source)["plan"]==GPU,"parent models")
    seeds=read(source)["job"]["seeds"]
    out=folder/"score.json"
    scheme=job["scheme"]
    cmd=[sys.executable,"-B","-u",__file__,str(old/"train"/parent),str(out),
         scheme,str(job["step"]),*map(str,seeds)]
    t0=time.perf_counter()
    subprocess.run(cmd,check=True)
    elapsed=time.perf_counter()-t0
    changed=baseline.compare(old,out,parent,job["step"])
    summary=read(out)
    raw=read(folder/"score-rows.json")
    check(raw["physics_steps"]==book.budget(scheme)["microsteps"], "recorded physical work")
    check(raw.get("execution","full")==scheme and summary.get("execution","full")==scheme,"scheme label")
    delta={}
    if changed:
        seed,panel=changed[0]
        for i in range(3):
            data=read(old/f"eval/{parent}-e{job['step']}-{i}-rows.json")
            for x in data["rows"]:
                if (x["seed"],x["panel"])==(seed,panel):
                    y,=[r for r in raw["rows"] if (r["seed"],r["panel"])==(seed,panel)]
                    delta=dict(seed=seed,panel=panel,fields=sorted(k for k in x if x[k]!=y.get(k)),
                               traces=sorted(k for k in x["hashes"] if x["hashes"][k]!=y["hashes"].get(k)))
        check(bool(delta),"first divergence")
    return dict(eligible=not changed,matched=72-len(changed),first=changed[:1],difference=delta,
                process_s=elapsed,score=sha(out),microsteps=raw["physics_steps"],logical=1658880000,
                **{k:summary[k] for k in ("loop_s","post_s","before_scoring_s","peak_torch_bytes","raw")})


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolation")
    run,out,scheme,u,*seeds=sys.argv[1:]
    launch(Path(run),Path(out),[(int(s),int(u)) for s in seeds],scheme)
