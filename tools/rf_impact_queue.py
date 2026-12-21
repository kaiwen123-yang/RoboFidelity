"""Only registered Go2 work, one GPU process per trial. No calendar-based transitions."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from robofidelity import impact_plan as plan, impact_specs as specs
from tools import rf_cost_queue as cost,rf_fuse_queue as old
from tools.rf_world_state import check,load,digest

FILES=(*cost.FILES,"robofidelity/deep21.py","robofidelity/impact21.py","robofidelity/impact_plan.py",
       "robofidelity/impact_specs.py","tools/rf_impact_queue.py","tools/rf_impact_exec.py",
       "tools/rf_impact_solver.py","tools/rf_impact_trace.py","tools/rf_impact_control.py",
       "tools/rf_impact_pilot.py","tools/rf_impact_train.py","tools/rf_impact_cpu.py",
       "tools/rf_impact_effects.py","tools/rf_impact_publish.py","tools/rf_impact_branch.py")
CORE=tuple("core-"+str(w) for w in range(512,4097,512))
PREP=("trace","resources",*CORE)
GATES=("control-deep","control-relay","pilot-audit")


def design(root):
    check(root.resolve()==Path("/root/autodl-tmp/robofidelity-20261217/impact21"),"campaign")
    base=root.parent
    files=("behave18/design.json","balance20/design.json","joint20/plan.json","accel20/plan.json",
           "fuse20/plan.json","cost21/plan.json","cost21/results/grid.json","cost21/results/extension.json",
           "cost21/results/meter.json","accel20/results/model.json","accel20/results/price.json",
           "behave18/models/local.json","joint20/scores/f1-fine-512.json")
    prior=set()
    for f in files[:6]:
        a=load(base/f)
        for key in ("pilot","screen","conditional_example","matrix","waves"):
            if isinstance(a.get(key),dict):prior.update(s for v in a[key].values() for s in v["seeds"])
    prior.update(range(994101,994117))
    p=plan.pilot()
    short=plan.screen()
    example=dict(candidate="fast_deep",winner="fast_deep",reference="fast",
                 fixed={k:k for k in plan.FIXED})
    phases=[{s for v in jobs.values() for s in v["seeds"]} for jobs in
            (p,short,plan.recheck(example),plan.long_runs(example))]
    check(not prior.intersection(set.union(*phases)) and len(set.union(*phases))==60,"reused cohort")
    return dict(schema="rf.impact.gpu.1",pins={k:digest(ROOT/k) for k in FILES},
                dependencies={f:digest(base/f) for f in files},cpu=digest(root/"cpu-plan.json"),
                evidence={k:digest(root/"results"/(k+".json")) for k in PREP},
                binary=digest(root/"lib/pack.so"),gates=list(GATES),pilot=p,screen=short,order=list(short),
                isolated_trace=dict(seed=217842,per_panel=12,kernels=["roundjt","deep","relay"]),
                recheck_example=plan.recheck(example),long_example=plan.long_runs(example),
                eligibility="Two exact orders and mean >=4% over fastest matched path, mixed beats high and ratio. "
                    "Then two clean orders beat both references and observed repeat variation. "
                    "A failed screen can be diagnosed but cannot be promoted.",
                timing="Full train process with graph setup, feedback and readback. Independent fixed E12 per 64. "
                    "Cold calibration supplementary. Publication separate. No speed claim from development trials.",
                deadline=None)


def verify(root,cfg):
    r=root/"results"
    for tag in ("widths","trace","control","pilot"):
        print("waiting",tag,flush=True)
        old.wait_for(root/"logs"/(tag+".rc"))
    for k in CORE:
        a=load(r/(k+".json"))
        check(a["variants"]==cfg["pins"]["robofidelity/deep21.py"] and not a["errors"] and
              all(a["summary"][m]["admissible"] for m in ("fixed","mvjt","roundjt","deep","relay")),"solver")
    for k in ("deep","relay"):
        c=load(r/("control-"+k+".json"))
        check(c["reference"]==cfg["dependencies"]["joint20/scores/f1-fine-512.json"] and c["exact"] and
              c["source"]==cfg["pins"]["tools/rf_impact_control.py"] and
              c["line"]==cfg["pins"]["robofidelity/deep21.py"] and c["signal_hashes"]==168 and
              c["raw"]["solver"]==k and c["raw"]["worlds"]==9216 and c["raw"]["training_updates"]==0
              and c["raw"]["rows"]==load(root.parent/"joint20/scores/f1-fine-512.json")["rows"],"control")
    t=load(r/"trace.json")
    check(t["engine"]==cfg["pins"]["tools/rf_impact_exec.py"] and t["binary"]==cfg["binary"]
          and len(t["rows"])==40 and t["stats"]["mixed"]["zip"]["pooled_pct"]>0,"feedback graph")
    a=load(r/"pilot-audit.json")
    check(set(a["proofs"])==set(cfg["pilot"])-{"pilot-serial"} and
          all(v["exact"] for v in a["proofs"].values()) and
          a["source"]==cfg["pins"]["tools/rf_impact_pilot.py"],"PPO")
    for k,spec in cfg["pilot"].items():
        data=load(root/"records"/(k+".json"))
        check(data["spec"]==spec and data["proof"]==digest(root/"run"/k/"complete.json"),"pilot")
    old.bind(r/"gates.json",dict(plan=digest(root/"plan.json"),
             evidence={k:digest(r/(k+".json")) for k in GATES}))


def guard(root,cfg):
    check(load(root/"plan.json")==cfg==design(root),"plan")
    gates=load(root/"results/gates.json")
    check(gates["plan"]==digest(root/"plan.json") and
          gates["evidence"]=={k:digest(root/"results"/(k+".json")) for k in GATES},"evidence")


def previous(root,cfg,complete):
    base=root.parent
    sixth=base/"cost21"
    end=sixth/"logs/queue.rc"
    sel=sixth/"results/selection.json"
    if complete:
        cost.predecessor(sixth,load(sixth/"plan.json"),True)
        for key in ("joint20","accel20","fuse20","cost21"):
            old.wait_for(base/key/"logs/queue.rc")
            check((base/key/"results/complete.json").exists(),"missing predecessor")
        prior=load(sixth/"results/complete.json")
        check(prior["plan"]==cfg["dependencies"]["cost21/plan.json"] and
              set(prior["units"])==set(load(sixth/"plan.json")["screen"])|set(load(sel)["jobs"])
              and all(digest(sixth/"done"/(n+".json"))==v for n,v in prior["units"].items()),"sixth closeout")
    while not sel.exists():
        if end.exists() and end.stat().st_size:
            old.wait_for(end)
            check(sel.exists(),"missing decision")
        time.sleep(45)
    d=load(sixth/"plan.json")
    check(len(d["screen"])==64 and cfg["dependencies"]["cost21/plan.json"]==digest(sixth/"plan.json"),"sixth")
    for k,spec in d["screen"].items():
        item=load(sixth/"done"/(k+".json"))
        check(item["spec"]==spec and item["record"]==digest(sixth/"records"/(k+".json")),"receipt")
    if not complete and all((base/k/"finished.json").exists() for k in ("behave18","balance20")):
        previous(root,cfg,True)


def pulses(root,prefix,results):
    # These branches deliberately evolve different policies. They must make
    # precisely the same precision requests after the four initial updates.
    keys=("draw","net4","evt4")
    tapes={}
    for k in keys:
        p=root/"run"/(prefix+"-"+k)/"masks.bin"
        check(digest(p)==results[k]["masks"],"mask identity")
        tapes[k]=p.read_bytes()
        check(len(tapes[k])==results[k]["spec"]["updates"]*32*8*64,"mask coverage")
    split=4*32*8*64
    check(len({v[split:] for v in tapes.values()})==1,"changed post-treatment budget")
    changed={k:sum((a^b).bit_count() for a,b in zip(tapes[k][:split],tapes["draw"][:split],strict=True))//2
             for k in keys[1:]}
    check(min(changed.values())>0,"no intervention")
    return dict(swaps=changed,common_suffix=hashlib.sha256(tapes["draw"][split:]).hexdigest(),
                treated_updates=4,matched_updates=results["draw"]["spec"]["updates"]-4)


def replay(root,cfg):
    result={}
    settings=cfg["isolated_trace"]
    for mode in settings["kernels"]:
        label="alone-"+mode
        path=root/"results"/(label+".json")
        if not path.exists():
            while old.gpu_set():time.sleep(45)
            print("isolated mask replay",mode,flush=True)
            with (root/"logs"/(label+".txt")).open("xb") as out:
                subprocess.run([sys.executable,"-B","-u",str(ROOT/"tools/rf_impact_trace.py"),
                       str(root),label,mode,str(settings["seed"]),str(settings["per_panel"])],
                       check=True,stdout=out,stderr=subprocess.STDOUT)
        d=load(path)
        check(d["kernel"]==mode and d["seed"]==settings["seed"] and len(d["rows"])==5*settings["per_panel"]
              and d["engine"]==cfg["pins"]["tools/rf_impact_exec.py"],"isolated replay")
        result[mode]=d
    return result


def stage(root,cfg,prefix,jobs):
    results={}
    proofs={}
    for name,spec in jobs.items():
        if not name.startswith(prefix+"-"):continue
        guard(root,cfg)
        if not prefix.startswith("s"):
            while old.gpu_set():time.sleep(45)
        with patch.object(old,"design",design),patch.object(old,"__file__",__file__):
            results[name.split("-",1)[1]]=old.wave(root,cfg,name,spec)
    ref=next(iter(results.values()))
    check(all(v["initial"]==ref["initial"] for v in results.values()),"input identity")
    refs={}
    if prefix.startswith("s"):
        refs={k:plan.base(k) for k in results if "_" in k}
    if prefix.startswith("r"):refs={"candidate":"reference","repeat":"reference"}
    if prefix.startswith("q"):refs={"best":"twin"}
    for k,b in refs.items():
        proofs[k]=old.prove(root,prefix+"-"+b,prefix+"-"+k)
    report=dict(times={k:d["train_s"] for k,d in results.items()},proofs=proofs,
                shared=any(d["shared"] for d in results.values()))
    if "draw" in results:report["pulses"]=pulses(root,prefix,results)
    if prefix.startswith("q"):
        charge=load(root.parent/"cost21/results/gates.json")["calibration_s"] if "draw" in results else 0.
        report.update(calibration_s=charge,decision=cost.quality(results,charge))
    old.bind(root/"results"/(prefix+"-audit.json"),report)
    if prefix.startswith("q"):check(proofs["best"]["exact"],"long comparison")
    return report


def run(root):
    cfg=design(root)
    old.bind(root/"plan.json",cfg)
    print("registered",digest(root/"plan.json"),len(cfg["screen"]),flush=True)
    verify(root,cfg)
    print("verified controls and real PPO; waiting for 64 cost21 screens",flush=True)
    previous(root,cfg,False)
    short=plan.screen()
    result=[stage(root,cfg,k,short) for k in ("s1","s2")]
    pick=plan.choose(result)
    again=plan.recheck(pick)
    old.bind(root/"results/shortlist.json",dict(pick,jobs=again,order=list(again)))
    print("recheck",pick["candidate"],"eligible",pick["promotable"],flush=True)
    reports=[]
    isolated={}
    if again:
        print("waiting for all six GPU owners to finish",flush=True)
        previous(root,cfg,True)
        isolated=replay(root,cfg)
        reports=[stage(root,cfg,k,again) for k in ("r1","r2")]
    decision=plan.decide(pick,reports)
    extra=plan.expand(decision)
    old.bind(root/"results/selection.json",dict(decision,jobs=extra,order=list(extra),isolated=isolated,
             paired_audits=reports))
    long=plan.long_runs(decision)
    print("promotion",decision["winner"],len(long),flush=True)
    if long:
        for stage_id in ("q1","q2"):stage(root,cfg,stage_id,long)
    old.bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),
             units={k:digest(root/"done"/(k+".json")) for k in (*short,*extra)},selected=decision))
    print("completed",len(short)+len(extra),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"dedicated GPU queue")
    root=Path(sys.argv[1])
    if len(sys.argv)==4:
        name=sys.argv[2]
        cfg=design(root)
        guard(root,cfg)
        if name.startswith("s"):mapping=cfg["screen"]
        elif name.startswith("r"):mapping=plan.recheck(load(root/"results/shortlist.json"))
        else:mapping=plan.long_runs(load(root/"results/selection.json"))
        check(sys.argv[3]=="train" and load(root/"specs"/(name+".json"))==mapping[name],"spec")
        from tools.rf_impact_train import train
        train(root,name,mapping[name])
    else:
        with (root/"logs/owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
