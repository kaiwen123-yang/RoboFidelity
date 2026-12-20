"""D54: serial GPU work, immutable design and independent full-physics assessments."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT),str(ROOT/"scripts")]
from robofidelity import joint20 as design
from tools.rf_world_state import check, digest, load, save

WORKER = ROOT/"tools/rf_joint_train.py"
FILES = ("tools/rf_joint_queue.py", "tools/rf_joint_train.py", "robofidelity/joint20.py",
         "robofidelity/clock20.py", "robofidelity/tail20.py", "robofidelity/speed_solver.py",
         "tools/rf_speed_train.py", "tools/rf_behavior_eval.py", "tools/rf_six_evaluate.py",
         "tools/rf_behavior_audit.py", "tools/rf_behavior_train.py","tools/rf_behavior_gpu.py",
         "tools/rf_joint_scan.py", "robofidelity/rf_train.py")


def register(root):
    jobs = design.matrix()
    prior = set()
    for p in ("behave18","balance20"):
        for row in load(root.parent/p/"design.json")["waves"].values():
            prior.update(row["seeds"])
    check(not prior.intersection(s for v in jobs.values() for s in v["seeds"]),"training seed overlap")
    return dict(schema="rf.joint20.v1", files={f:digest(ROOT/f) for f in FILES}, scan=digest(root/"scan.json"),
                head=digest(root/"budget/heads.json"), risk="L128 whole; protected votes 32..480",
                points=list(design.POINTS),matrix=jobs,order=list(jobs),smoke=list(design.SMOKE),
                criterion=dict(total=816,panel=256,falls=11,consecutive=2,pass_margin_pp=2,saving_pct=15),
                cost="train subprocess + eight independent E12 subprocesses; upload separately",
                tail="best 4096 median among exact four-kernel variants; test even if negative in short trials",
                gate="require all 8 short identities and at least one joint/gray ratio <=1.10 for full joint",
                card="shared, one additional GPU child, reverse order in second group")


def bind(file,obj):
    if not file.exists():
        save(file,obj)
    check(load(file)==json.loads(json.dumps(obj)), "changed "+file.name)


def compare(root,left,right):
    from tools import rf_behavior_audit as audit
    a,b = [load(root/"records"/(k+".json")) for k in (left,right)]
    n = b["spec"]["updates"]
    seeds = b["seeds"]
    check(a["spec"]["updates"]==n and a["method"]==b["method"], "method mismatch")
    x,y = [root/"run"/k for k in (left,right)]
    try:
        evidence = audit.compare(x,y,n,seeds)
        check(evidence["weights"],"missing final checkpoint")
        a1,b1 = [load(root/"results"/(k+".json")) for k in (left,right)]
        idx = [a["seeds"].index(i) for i in seeds]
        for u,v in zip(a1["choices"],b1["choices"],strict=True):
            for c,d in zip(u,v,strict=True):
                check([[k[j] for j in idx] for k in c]==d,"votes or actions differ")
        for s in map(str,seeds):
            for p in b["learners"][s]["checkpoints"]:
                l,r = [audit.checkpoint(z/s,int(p)) for z in (x,y)]
                for k in audit.KEYS:
                    check(audit.equal(l[k],r[k]),"checkpoint "+p+" "+k+" "+s)
        if n==512:
            for step in design.POINTS:
                l,r = [load(root/"scores"/f"{z}-{step}.json")["rows"] for z in (left,right)]
                check(all({k:v for k,v in row.items() if k!="checkpoint"}==
                          {k:v for k,v in alt.items() if k!="checkpoint"}
                          for row,alt in zip(l,r,strict=True)), "E12 divergence "+str(step))
        return dict(exact=True, evidence=evidence)
    except (AssertionError,ValueError) as exc:
        return dict(exact=False, first=str(exc)[:180])


def execute(root,name,phase,plan):
    check(register(root)==plan, "pinned dependencies changed")
    log = root/"logs"/f"{name}-{phase}.txt"
    receipt = root/"logs"/f"{name}-{phase}.json"
    if receipt.exists():
        return load(receipt)["seconds"]
    started = time.time()
    clock = time.monotonic()
    print(started,name,phase,flush=True)
    with log.open("xb") as stream:
        subprocess.run([sys.executable,"-B","-u",str(WORKER),str(root),name,str(phase)],
                       stdout=stream,stderr=subprocess.STDOUT,check=True)
    seconds = time.monotonic()-clock
    save(receipt,dict(seconds=seconds,started=started,finished=time.time(),log=digest(log)))
    return seconds


def wave(root,name,spec,plan):
    from tools import rf_behavior_eval as score
    bind(root/"specs"/(name+".json"),spec)
    dest = root/"done"/(name+".json")
    if dest.exists():
        check(load(dest)["spec"]==spec,"completed specification")
        return load(dest)
    train = execute(root,name,"train",plan)
    record = load(root/"records"/(name+".json"))
    check(record["spec"]==spec and record["code"]==plan["files"]["tools/rf_joint_train.py"]
          and record["trial"]==digest(root/"results"/(name+".json")), "unbound trial")
    row = {k:record[k] for k in ("seeds","spec","mixed","grouped_calls","substeps","loop_s","fine_pct","resets")}
    row.update(train_s=train,initial={k:v["init"] for k,v in record["learners"].items()},
               record=digest(root/"records"/(name+".json")),eval_s={},score_files={})
    if spec["updates"]==512:
        scores = {}
        for step in design.POINTS:
            elapsed = execute(root,name,step,plan)
            path = root/"scores"/f"{name}-{step}.json"
            scores[step] = score.summarize(load(path),record,step)
            row["score_files"][str(step)] = digest(path)
            row["eval_s"][str(step)] = elapsed
        row.update(design.endpoints(scores),scores=scores,total_s=train+sum(row["eval_s"].values()))
    save(dest,row)
    print("audited",name,round(train,3),row.get("pass_rate"),flush=True)
    return load(dest)


def group(root,b,stage,results):
    prefix = stage+str(b)+"-"
    records = {k[len(prefix):]:v for k,v in results.items() if k.startswith(prefix)}
    ref = records["gray"]
    same = {}
    for k,v in records.items():
        check(all(ref["initial"][s]==i for s,i in v["initial"].items()),"unpaired starts "+k)
    for arm in ("groups","solo","reverse","joint","tail"):
        if arm in records:
            base = "protected" if arm=="tail" else "gray"
            same[prefix+arm] = compare(root,prefix+base,prefix+arm)
    part = {k:{f:v[f] for f in ("train_s","loop_s","mixed","grouped_calls","substeps","resets","fine_pct")}
            for k,v in records.items()}
    bind(root/"results"/(prefix+"audit.json"),dict(identities=same,measurements=part))
    return records,same


def ready(path):
    while not path.exists():
        time.sleep(12)
    check(path.read_text().strip()=="0","predecessor "+path.name)


def run(root):
    plan = register(root)
    bind(root/"plan.json",plan)
    print("registered",len(plan["matrix"]),digest(root/"plan.json"),flush=True)
    ready(root/"logs/smoke.rc")
    for other in design.SMOKE[1:]:
        check(compare(root,design.SMOKE[0],other)["exact"],"integration check")
    ready(root/"logs/scan.rc")
    scan = load(root/"results/selection.json")
    check(scan["scan"]==plan["scan"],"scan identity")
    candidate = scan["indexed"]
    print("screening",candidate,flush=True)
    rows = {}
    skipped = {}
    identities = {}
    full = {}
    gate = None
    for stage in ("p","f"):
        for b in (1,2):
            for name,task in plan["matrix"].items():
                if not name.startswith(stage+str(b)+"-"):
                    continue
                spec = task.copy()
                if spec["variant"]=="indexed":
                    if not candidate or (gate and not gate["joint"]):
                        skipped[name] = "no admissible indexed kernel or failed short gate"
                        continue
                    spec["variant"] = candidate
                if stage=="f" and spec["arm"]=="gray" and not gate["grouping"]:
                    skipped[name] = "layout drift"
                    continue
                rows[name] = wave(root,name,spec,plan)
            if stage=="f" and not gate["grouping"]:
                full[b] = {k[3:]:v for k,v in rows.items() if k.startswith("f"+str(b)+"-")}
                continue
            rec,checks = group(root,b,stage,rows)
            identities.update({k:v["exact"] for k,v in checks.items()})
            if stage=="f":
                full[b] = rec
        if stage=="p":
            ratios = []
            for b in (1,2):
                a = f"p{b}-"
                if not candidate:
                    identities[a+"joint"] = identities[a+"tail"] = False
                ratios.append(rows[a+"joint"]["loop_s"]/rows[a+"gray"]["loop_s"] if candidate else 1.)
            gate = design.promotion(identities.copy(), ratios)
            bind(root/"results/promotion.json",gate)
            print("gate",gate,flush=True)
    pairs = {}
    for arm in full[1]:
        if arm!="fine":
            pairs[arm] = design.paired(full,arm,"fine")
    if "joint" in full[1]:
        pairs["joint-vs-gray"] = design.paired(full,"joint","gray")
        for k in ("joint","joint-vs-gray"):
            pairs[k]["reproduced"] = all(identities[f"f{b}-joint"] for b in (1,2))
            pairs[k]["screen"] &= pairs[k]["reproduced"]
    bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),pairs=pairs,
         identities=identities,skipped=skipped,units={k:digest(root/"done"/(k+".json")) for k in rows}))
    print("done",len(rows),skipped,flush=True)


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and not os.environ.get("W61_SLOTS") and __debug__,"scope")
    base = Path(sys.argv[1])
    with (base/"logs/queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(base)
