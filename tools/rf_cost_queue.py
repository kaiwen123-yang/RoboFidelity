"""One D54 GPU worker after the registered screening gates. No calendar cutoff."""
import fcntl
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_fuse_queue as old
from tools.rf_world_state import check,load,digest
from robofidelity import cost_plan as plan,private21

FILES=(*old.PINS,"robofidelity/contact21.py","robofidelity/rounded21.py","robofidelity/cost21.py",
       "robofidelity/shape21.py","robofidelity/private21.py","robofidelity/cost_pack.cu",
       "robofidelity/cost_plan.py","tools/rf_cost_queue.py","tools/rf_cost_line.py","tools/rf_cost_round.py",
       "tools/rf_cost_control.py","tools/rf_cost_grid.py","tools/rf_cost_exec.py","tools/rf_cost_meter.py",
       "tools/rf_cost_preflight.py","tools/rf_cost_replay.py","tools/rf_cost_train.py","tools/rf_tail20.py",
       "tools/rf_speed_solver.py","tools/rf_speed_trace.py","tools/rf_behavior_fit.py","tools/rf_speed_budget.py")
STUDIES=("line-4096","rounded-128","rounded-1024","rounded-2048","rounded-3072","rounded-3968","rounded-4096","grid")
GATES=("extension","meter","replay","control","pilot-audit")


def design(root):
    check(root.resolve()==Path("/root/autodl-tmp/robofidelity-20261217/cost21"),"campaign")
    base=root.parent
    deps=("behave18/design.json","balance20/design.json","joint20/plan.json","accel20/plan.json",
          "fuse20/plan.json","behave18/models/local.json","accel20/results/model.json",
          "accel20/results/price.json","joint20/scores/f1-fine-512.json")
    historical=set()
    for f,k in zip(deps[:4],("waves","waves","matrix","matrix"),strict=True):
        historical.update(s for job in load(base/f)[k].values() for s in job["seeds"])
    previous=load(base/deps[4])
    for k in ("pilot","screen","conditional_example"):
        historical.update(s for job in previous[k].values() for s in job["seeds"])
    p=plan.pilot()
    short=plan.screen()
    full=plan.expand(dict(winner="fast_auto",static_winner=None,fixed={k:k for k in plan.FIXED}))
    phases=[{s for v in jobs.values() for s in v["seeds"]} for jobs in (p,short,full)]
    check(not historical.intersection(set.union(*phases)) and len(set.union(*phases))==44,"seed overlap")
    return dict(schema="rf.cost.design.1",pins={k:digest(ROOT/k) for k in FILES},
                binary=digest(root/"lib/pack.so"),dependencies={k:digest(base/k) for k in deps},
                evidence={k:digest(root/"results"/(k+".json")) for k in STUDIES},gates=list(GATES),
                pilot=p,screen=short,sequence=list(short),conditional_order=list(full),
                conditions="Six pilot jobs, exact frozen control, serial/dual/auto/shape, moved peers. "
                    "Wait for all 38 predecessor screens. Long work waits for all five older GPU campaigns.",
                promotion="Matched directions and exact training, private time savings vs shared, dual and high, "
                    "or a consistent solver gain over both fixed and mvjt. At most one paired full campaign.",
                timing="Use synchronized cost rotation, charge full calibration separately and in cold budgets. "
                    "No inference of time to qualification from update count or pilot speed.",
                deadline=None)


def verify(root,cfg):
    r=root/"results"
    for name in ("extension","meter","control","pilot"):
        print("waiting for",name,flush=True)
        old.wait_for(root/"logs"/(name+".rc"))
    for key in ("grid","extension"):
        g=load(r/(key+".json"))
        check(g["source"]==cfg["pins"]["tools/rf_cost_grid.py"] and g["binary"]==cfg["binary"]
              and g["routing"]==cfg["pins"]["tools/rf_cost_exec.py"]
              and all(not any(k["delta"].values()) for k in g["identity"]),"grid")
    m=load(r/"meter.json")
    private21.verified([load(r/(k+".json")) for k in ("grid","extension")],m)
    check(m["grids"]==[digest(r/(k+".json")) for k in ("grid","extension")]
          and m["binary"]==cfg["binary"] and m["plan"]==cfg["pins"]["robofidelity/private21.py"]
          and m["source"]==cfg["pins"]["tools/rf_cost_meter.py"],"pricing")
    c=load(r/"control.json")
    check(c["exact"] and c["signal_hashes"]==168 and c["raw"]["worlds"]==9216 and c["raw"]["solver"]=="roundjt"
          and c["reference"]==cfg["dependencies"]["joint20/scores/f1-fine-512.json"]
          and c["line"]==cfg["pins"]["robofidelity/rounded21.py"]
          and c["source"]==cfg["pins"]["tools/rf_cost_control.py"],"control")
    a=load(r/"pilot-audit.json")
    check(set(a["proofs"])==set(cfg["pilot"])-{"pilot-serial"} and all(v["exact"] for v in a["proofs"].values())
          and a["source"]==cfg["pins"]["tools/rf_cost_preflight.py"],"short runs")
    for k,spec in cfg["pilot"].items():
        rec=load(root/"records"/(k+".json"))
        check(rec["spec"]==spec and rec["proof"]==digest(root/"run"/k/"complete.json"),"pilot receipt")
    replay=load(r/"replay.json")
    check(replay["model"]==cfg["dependencies"]["accel20/results/model.json"]
          and replay["meter"]==digest(r/"meter.json") and replay["n"]==7680,"proxy")
    # Conservative upper accounting. Exclude time spent waiting for the preceding solver sweep.
    def stamp(name):return (root/"logs"/name).stat().st_mtime
    calibration=(stamp("grid.rc")-stamp("grid.bash"))+(stamp("meter.rc")-stamp("width.rc"))
    check(calibration>0,"calibration clock")
    gates=dict(plan=digest(root/"plan.json"),calibration_s=calibration,
               evidence={f:digest(r/(f+".json")) for f in GATES})
    old.bind(r/"gates.json",gates)
    return gates


def guard(root,cfg):
    check(load(root/"plan.json")==cfg==design(root),"input drift")
    gate=load(root/"results/gates.json")
    check(gate["plan"]==digest(root/"plan.json") and
          gate["evidence"]=={f:digest(root/"results"/(f+".json")) for f in GATES},"gate drift")


def predecessor(root,cfg,full):
    base=root.parent/"fuse20"
    rc=base/"logs/queue.rc"
    if full:
        for key in ("behave18","balance20"):
            path=base.parent/key/"finished.json"
            old.wait_for(path)
            check(load(path)["waves"],"old work")
        old.wait_for(rc)
        end=load(base/"results/complete.json")
        check(end["plan"]==cfg["dependencies"]["fuse20/plan.json"] and
              all(digest(base/"done"/(k+".json"))==v for k,v in end["units"].items()),"fifth receipt")
    selected=base/"results/selection.json"
    while not selected.exists():
        if rc.exists() and rc.stat().st_size:
            old.wait_for(rc)
            check(selected.exists(),"missing predecessor decision")
        time.sleep(45)
    previous=load(base/"plan.json")
    check(digest(base/"plan.json")==cfg["dependencies"]["fuse20/plan.json"] and len(previous["screen"])==38,
          "predecessor")
    for n,spec in previous["screen"].items():
        result=load(base/"done"/(n+".json"))
        check(result["spec"]==spec and result["record"]==digest(base/"records"/(n+".json")),"screen")
    if full:check(set(end["units"])==set(previous["screen"])|set(load(selected)["jobs"]),"old long work")


def quality(results,calibration):
    # Report the observed timeline and an additional cold charge for a new GPU.
    best=results["best"]
    decision={}
    for k,r in results.items():
        if k=="best":continue
        raw=plan.compare_quality(best,r)
        cold=dict(best)
        cold["observed_s"]+=calibration
        cold["events"]={s:{f:(v+calibration if v is not None and f in ("ready_s","first_s") else v)
                           for f,v in d.items()} for s,d in best["events"].items()}
        decision[k]=dict(warm=raw,cold=plan.compare_quality(cold,r))
    return decision


def stage(root,cfg,prefix,jobs,calibration=0.):
    results={}
    proofs={}
    changed={}
    off={}
    for name,spec in jobs.items():
        if not name.startswith(prefix+"-"):continue
        guard(root,cfg)
        key=name.split("-",1)[1]
        with patch.object(old,"design",design),patch.object(old,"__file__",__file__):
            results[key]=old.wave(root,cfg,name,spec)
        if spec["arm"] in private21.POLICIES:
            blocks=[json.loads(x) for x in (root/"run"/name/"blocks.jsonl").read_bytes().splitlines()]
            changed[key]=sum(b["changed_from_gain"] for b in blocks)
            off[key]=sum(v!=128 for b in blocks for counts in b["quota"] for v in counts)
    first=next(iter(results.values()))
    check(all(v["initial"]==first["initial"] for v in results.values()),"unmatched starts")
    long=prefix.startswith("q")
    for k in results:
        ref=("twin" if k=="best" else None) if long else plan.twin(k)
        if ref:proofs[k]=old.prove(root,prefix+"-"+ref,prefix+"-"+k)
    report=dict(times={k:v["train_s"] for k,v in results.items()},proofs=proofs,off_quota=off,
                cost_changes=changed,observed_other_jobs=any(v["shared"] for v in results.values()))
    if long:
        report.update(calibration_s=calibration,decision=quality(results,calibration))
    old.bind(root/"results"/(prefix+"-audit.json"),report)
    if long:check(proofs["best"]["exact"],"long-run divergence")
    return report


def run(root):
    cfg=design(root)
    old.bind(root/"plan.json",cfg)
    print("registered",digest(root/"plan.json"),len(cfg["screen"]),flush=True)
    gates=verify(root,cfg)
    print("verified preflight. Waiting for all 38 previous screens",flush=True)
    predecessor(root,cfg,False)
    short=plan.screen()
    reports=[stage(root,cfg,p,short) for p in ("s1","s2")]
    pick=plan.select(reports,load(root/"results/replay.json"),load(root/"results/meter.json")["saving_pct"])
    full=plan.expand(pick)
    old.bind(root/"results/selection.json",dict(pick,jobs=full,order=list(full)))
    print("selection",pick["winner"],pick["static_winner"],len(full),flush=True)
    if full:
        print("waiting for receipt of all original jobs",flush=True)
        predecessor(root,cfg,True)
        for p in ("q1","q2"):
            stage(root,cfg,p,full,gates["calibration_s"] if pick["winner"] else 0.)
    units={n:digest(root/"done"/(n+".json")) for n in (*short,*full)}
    old.bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),units=units,selected=pick,
             scope="development evidence, no inference from pilot or two orders alone"))
    print("finished",len(units),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"standalone")
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        name=sys.argv[2]
        cfg=design(root)
        guard(root,cfg)
        jobs=cfg["screen"] if name.startswith("s") else plan.expand(load(root/"results/selection.json"))
        check(sys.argv[3]=="train" and jobs[name]==load(root/"specs"/(name+".json")),"identity")
        from tools.rf_cost_train import train
        train(root,name,jobs[name])
    else:
        with (root/"logs/owner.lock").open("a") as owner:
            fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
