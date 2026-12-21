"""Eighth D54 queue. Wait on real gates, without owning the older processes."""
import fcntl
import os
from pathlib import Path
import sys
import time
import subprocess
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import blend_plan as plan,order21 as orders
from tools import rf_impact_queue as seventh,rf_fuse_queue as old,rf_cost_queue as costs
from tools.rf_world_state import check,save,load,digest

FILES=(*seventh.FILES,"robofidelity/blend21.cu","robofidelity/blend_specs.py","robofidelity/order21.py",
    "robofidelity/roster21.py","robofidelity/blend_plan.py","tools/rf_blend_exec.py","tools/rf_blend_queue.py",
    "tools/rf_blend_train.py","tools/rf_blend_guard.py","tools/rf_blend_cpu.py","tools/rf_blend_parents.py",
    "tools/rf_blend_branch.py","tools/rf_blend_trace.py","tools/rf_blend_pool.py","tools/rf_blend_pool_check.py",
    "tools/rf_blend_pilot.py","tools/rf_blend_publish.py","scripts/p08/v2_graph.py","scripts/p08/v2_batch.py")
PRE=("pilot-audit","trace","pool-audit","pool-ref","pool-flow","pool-resume")
TESTS=("sustained-ref","sustained-flow","sustained-resume","sustained-audit")


def design(root):
    check(root.resolve()==Path("/root/autodl-tmp/robofidelity-20261217/blend21"),"scope")
    prior=load(root.parent/"impact21/plan.json")
    check(prior==seventh.design(root.parent/"impact21"),"previous design")
    ids=set()
    for key in ("pilot","screen","recheck_example","long_example"):
        ids.update(s for job in prior[key].values() for s in job["seeds"])
    candidate=dict(candidate="fast_wave",reference="fast",winner="fast_wave")
    phases=(plan.pilot(),plan.screen(),plan.recheck(candidate),plan.long_runs(candidate))
    seeds=[{s for a in phase.values() for s in a["seeds"]} for phase in phases]
    seeds.extend([set(range(1011101,1011113)),set(range(1011201,1011213))])
    unique=set.union(*seeds)
    check(len(unique)==80 and min(unique)>max(ids),"cohort collision")
    deps=("impact21/plan.json","joint20/records/f2-joint.json","joint20/records/f2-clock.json",
          "joint20/records/f1-joint.json","cost21/results/grid.json","cost21/results/extension.json",
          "cost21/results/meter.json","cost21/results/gates.json","accel20/results/model.json",
          "accel20/results/price.json","behave18/models/local.json")
    return dict(schema="rf.blend.design.1",pins={f:digest(ROOT/f) for f in FILES},
        dependencies={f:digest(root.parent/f) for f in deps},cpu=digest(root/"cpu-plan.json"),
        evidence={f:digest(root/"results"/(f+".json")) for f in PRE},
        binary=digest(root/"lib/pack.so"),pilot=phases[0],screen=phases[1],sequence=list(phases[1]),
        conditional_example=phases[2]|phases[3],stress=dict(first=1011201,scale=4,files=list(TESTS)),
        isolated=dict(kernel="roundjt",seed=832042,size=8),
        admission="Keep the first seven queues. Verify CPU closure, restart and all seventh-batch screens. "
        "Two counterbalanced orders, exact masks and optimizer states. Isolated repeat must beat timing spread. "
        "Diagnostic fallback cannot be upgraded. Learning gate requires four-order support on held-out seeds.",
        acceptance="4 percent is an engineering filter. Conditional full budgets require independent E12 "
        "and equal-quality 15 percent evaluation separately.",deadline=None)


def prerequisites(root,cfg):
    r=root/"results"
    for name in ("nativecheck","trace","pilot","poolproof","stress","cpu"):
        print("waiting",name,flush=True)
        old.wait_for(root/"logs"/(name+".rc"))
    for stem in ("pool","sustained"):
        report=load(r/(stem+"-audit.json"))
        check(report["exact"] and not report["differences"] and report["identities"]==12 and
            report["updates"]==(24 if stem=="pool" else 96) and
            report["processes"][-1]!=report["resume"]["pid"] and
            all(v==digest(r/(k+".json")) for k,v in report["files"].items()),"roster")
    trace=load(r/"trace.json")
    check(trace["binary"]==cfg["binary"] and trace["driver"]==cfg["pins"]["tools/rf_blend_exec.py"]
          and trace["cuda"]==cfg["pins"]["robofidelity/blend21.cu"] and len(trace["rows"])==32,"trace")
    pilots=load(r/"pilot-audit.json")
    check(set(pilots["rows"])==set(cfg["pilot"]) and set(pilots["proofs"])==set(cfg["pilot"])-{"pilot-olddual"}
          and all(v["exact"] for v in pilots["proofs"].values()),"PPO")
    for k,spec in cfg["pilot"].items():
        check(load(root/"records"/(k+".json"))["spec"]==spec and
              digest(root/"records"/(k+".json"))==pilots["rows"][k]["record"],"trial")
    data=load(r/"effects.json")
    check(set(map(int,data["subjects"]))==set(orders.SEEDS) and
          data["model"]==digest(r/"order-model.json") and data["plan"]==cfg["cpu"] and
          all(digest(root/"cpu"/("seed-"+k+".json"))==v for k,v in data["subjects"].items()),"interventions")
    check(load(r/"order-model.json")["seeds"]==list(orders.DEV),"holdout")
    old.bind(r/"gates.json",dict(plan=digest(root/"plan.json"),
             verified={k:digest(r/(k+".json")) for k in (*TESTS,"effects","order-model")},
             sustained=load(r/"sustained-audit.json")))
    print("all gates complete; waiting for impact21 screens",flush=True)


def guard(root,cfg):
    check(cfg==load(root/"plan.json")==design(root),"changed program")
    gate=load(root/"results/gates.json")
    check(gate["plan"]==digest(root/"plan.json") and
          all(digest(root/"results"/(k+".json"))==v for k,v in gate["verified"].items()),"drift")


def upstream(root,all_done):
    ref=root.parent/"impact21"
    plan7=load(ref/"plan.json")
    if all_done:
        seventh.previous(ref,plan7,True)
        old.wait_for(ref/"logs/queue.rc")
        end=load(ref/"results/complete.json")
        check(end["plan"]==digest(ref/"plan.json") and set(end["units"])==set(plan7["screen"])|
              set(load(ref/"results/selection.json")["jobs"]) and
              all(digest(ref/"done"/(k+".json"))==v for k,v in end["units"].items()),"seventh closeout")
    path=ref/"results/shortlist.json"
    while not path.exists():
        if (ref/"logs/queue.rc").exists():
            old.wait_for(ref/"logs/queue.rc")
            check(path.is_file(),"prior shortlist missing")
        time.sleep(45)
    check(len(plan7["screen"])==80,"screen count")
    for k,spec in plan7["screen"].items():
        d=load(ref/"done"/(k+".json"))
        check(d["spec"]==spec and d["record"]==digest(ref/"records"/(k+".json")),"seventh receipt")
    if not all_done and all((root.parent/k/"finished.json").is_file() for k in ("behave18","balance20")):
        upstream(root,True)


def isolation():
    while old.gpu_set():time.sleep(45)


def stage(root,cfg,prefix,jobs):
    trials={}
    for k,spec in jobs.items():
        if not k.startswith(prefix+"-"):continue
        guard(root,cfg)
        if not prefix.startswith("s"):isolation()
        elif all((root.parent/q/"finished.json").is_file() for q in ("behave18","balance20")):
            upstream(root,True)
        with patch.object(old,"design",design),patch.object(old,"__file__",__file__):
            trials[k.split("-",1)[1]]=old.wave(root,cfg,k,spec)
    init=next(iter(trials.values()))["initial"]
    check(all(v["initial"]==init for v in trials.values()),"initial state")
    if prefix.startswith("s"):
        refs={k:k.split("_")[0] for k in trials if "_" in k}
    elif prefix.startswith("r"):refs={"candidate":"reference","repeat":"reference"}
    else:refs={"best":"twin"}
    proofs={a:old.prove(root,prefix+"-"+b,prefix+"-"+a) for a,b in refs.items()}
    report=dict(times={k:t["train_s"] for k,t in trials.items()},shared=any(t["shared"] for t in trials.values()),
                proofs=proofs)
    if prefix.startswith("s"):
        records=root/"run"
        a,b=[(records/(prefix+"-"+k)/"masks.bin").read_bytes() for k in ("safe","draw")]
        meta=load(records/(prefix+"-safe")/"live.json")
        check(len(a)==len(b) and meta["fit"]==digest(root/"results/order-model.json"),"veto")
        report["veto"]=dict(accepted=meta["safe_accepted"],changed=sum((x^y).bit_count() for x,y in zip(a,b))//2)
    if prefix.startswith("q"):
        calibration=load(root.parent/"cost21/results/gates.json")["calibration_s"]
        report.update(decision=costs.quality(trials,calibration),calibration_s=calibration,
                      scope="Engineering comparison; disclose the separate CPU intervention study before any claim.")
    old.bind(root/"results"/(prefix+"-audit.json"),report)
    if prefix.startswith("q"):check(proofs["best"]["exact"],"divergence")
    return report


def run(root):
    cfg=design(root)
    old.bind(root/"plan.json",cfg)
    print("registered",len(cfg["screen"]),digest(root/"plan.json"),flush=True)
    prerequisites(root,cfg)
    upstream(root,False)
    jobs=plan.screen()
    blocks=[stage(root,cfg,k,jobs) for k in ("s1","s2")]
    pick=plan.choose(blocks,load(root/"results/effects.json"))
    again=plan.recheck(pick)
    old.bind(root/"results/shortlist.json",dict(pick,jobs=again,order=list(again)))
    more=[]
    trace=None
    if again:
        print("waiting for all seven GPU campaigns",flush=True)
        upstream(root,True)
        s=cfg["isolated"]
        path=root/"results/isolated.json"
        if not path.exists():
            isolation()
            with (root/"logs/isolated.txt").open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_blend_trace.py"),str(root),
                   "isolated",str(s["seed"]),str(s["size"]),s["kernel"]],check=True,stdout=out,stderr=subprocess.STDOUT)
        trace=load(path)
        check(trace["seed"]==s["seed"] and len(trace["rows"])==s["size"]*8,"independent inputs")
        more=[stage(root,cfg,k,again) for k in ("r1","r2")]
    choice=plan.decide(pick,more)
    remaining=plan.expand(choice)
    old.bind(root/"results/selection.json",dict(choice,jobs=remaining,order=list(remaining),trace=trace))
    long=plan.long_runs(choice)
    print("promotion",choice["winner"],len(long),flush=True)
    if long:
        for k in ("q1","q2"):stage(root,cfg,k,long)
    old.bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),decision=choice,
          units={k:digest(root/"done"/(k+".json")) for k in (*jobs,*remaining)}))
    print("complete",flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"dedicated")
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        name=sys.argv[2]
        cfg=design(root)
        guard(root,cfg)
        if name.startswith("s"):jobs=cfg["screen"]
        elif name.startswith("r"):jobs=plan.recheck(load(root/"results/shortlist.json"))
        else:jobs=plan.long_runs(load(root/"results/selection.json"))
        check(sys.argv[3]=="train" and jobs[name]==load(root/"specs"/(name+".json")),"identity")
        from tools.rf_blend_guard import run as train
        train(root,name,jobs[name])
    else:
        with (root/"logs/owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
