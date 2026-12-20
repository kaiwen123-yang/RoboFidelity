"""One extra serial GPU worker. Resume only at independently verified process boundaries."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"tools"),str(ROOT/"scripts")]
from robofidelity import fuse_plan as plan
from tools.rf_world_state import load,save,digest,check

PINS=("robofidelity/fuse_plan.py","robofidelity/fuse_line.py","robofidelity/fuse_pack.cu",
      "robofidelity/accel_solver.py","robofidelity/speed_solver.py","robofidelity/behavior.py",
      "robofidelity/rf_train.py","scripts/p08/v3_fusion.py","tools/rf_fuse_queue.py",
      "tools/rf_fuse_train.py","tools/rf_fuse_exec.py","tools/rf_fuse_probe.py","tools/rf_fuse_trace.py",
      "tools/rf_fuse_line.py","tools/rf_fuse_streams.py","tools/rf_fuse_control.py","tools/rf_behavior_train.py",
      "tools/rf_behavior_gpu.py","tools/rf_behavior_audit.py","tools/rf_accel_train.py",
      "tools/rf_accel_world.py","tools/rf_joint_train.py","tools/rf_behavior_eval.py","tools/rf_six_evaluate.py",
      "tools/rf_six_report.py","tools/rf_long_eval.py")
PROBES=("mass-1024","mass-3072","mass-4096","route-check","route-4096","route-mvjt",
        "phases","slots-audit","slots-dual","intervals")


def bind(file,obj):
    if not file.exists():
        save(file,obj)
    check(load(file)==json.loads(json.dumps(obj)),"changed "+file.name)


def design(root):
    p,s=plan.cases()
    old=root.parent
    previous=set()
    for key in ("behave18","balance20"):
        previous.update(x for a in load(old/key/"design.json")["waves"].values() for x in a["seeds"])
    for key in ("joint20","accel20"):
        previous.update(x for a in load(old/key/"plan.json")["matrix"].values() for x in a["seeds"])
    expansion=plan.expand(dict(winner="dual",fast_fixed=[]))
    phases=[{n for v in m.values() for n in v["seeds"]} for m in (p,s,expansion)]
    check(not previous.intersection(set.union(*phases)) and len(set.union(*phases))==40,"reused seed")
    return dict(schema="rf.fuse.design.1",pins={f:digest(ROOT/f) for f in PINS},
        dependencies={f:digest(old/f) for f in ("behave18/models/local.json","accel20/results/model.json",
            "accel20/results/price.json","accel20/plan.json","joint20/plan.json","behave18/design.json",
            "balance20/design.json")},binary=digest(root/"lib/pack.so"),
        evidence={key:digest(root/"results"/(key+".json")) for key in PROBES},pilot=p,screen=s,
        sequence=list(s),conditional_example=expansion,conditional_order=list(expansion),
        eligibility="Exact layouts, both orders faster than high and shared, average >=4% over shared. "
                    "4% is a development filter only. No qualification from this step.",
        long="Fresh paired seeds. All four older GPU queues must be finished before full training. "
             "Original full physics every 64 updates. Retain failures. No formal inference from two blocks.",
        bounds="clock includes initialization, training, saving and independent evaluation; "
               "offline calibration and transfers separately disclosed; not a final speed claim",
        deadline=None)


def wait_for(path):
    while not path.exists() or path.stat().st_size==0:
        time.sleep(45)
    if path.suffix==".rc":
        check(path.read_text().strip()=="0","predecessor did not succeed "+path.name)


def prove(root,ref,name):
    from tools import rf_behavior_audit as audit
    import torch
    torch.set_num_threads(1)
    records=[load(root/"records"/(n+".json")) for n in (ref,name)]
    paths=[root/"run"/n for n in (ref,name)]
    x,y=records
    u=x["spec"]["updates"]
    check(x["seeds"]==y["seeds"] and x["method"]==y["method"] and u==y["spec"]["updates"],"identity")
    for data,path in zip(records,paths):
        check(data["proof"]==digest(path/"complete.json") and data["masks"]==digest(path/"masks.bin"),"evidence")
    try:
        if x["masks"]!=y["masks"]:
            first,second=[(p/"masks.bin").read_bytes() for p in paths]
            for i,(a,b) in enumerate(zip(first,second,strict=True)):
                if a!=b:
                    tick,lane=divmod(i//64,len(x["seeds"]))
                    raise ValueError(f"mask tick {tick} seed {x['seeds'][lane]} world {i%64*8+8-(a^b).bit_length()}")
            raise ValueError("mask length")
        proof=audit.compare(*paths,u,x["seeds"])
        check(proof["weights"],"final checkpoint missing")
        for s in map(str,x["seeds"]):
            check(x["learners"][s]["init"]==y["learners"][s]["init"],"initializer")
            for z in sorted({1,u,*range(64,u+1,64)}):
                for path,record in zip(paths,records):
                    h=record["learners"][s]["checkpoints"][str(z)]["checkpoint"]
                    check(h==digest(path/s/f"update-{z:06d}.pt"),"checkpoint digest")
                left,right=[audit.checkpoint(p/s,z) for p in paths]
                for key in audit.KEYS:
                    check(audit.equal(left[key],right[key]),f"state {s} {z} {key}")
        if u==512:
            for step in plan.POINTS:
                left,right=[load(root/"scores"/f"{n}-{step}.json")["rows"] for n in (ref,name)]
                ignore=lambda row:{k:v for k,v in row.items() if k!="checkpoint"}
                check(all(ignore(a)==ignore(b) for a,b in zip(left,right,strict=True)),f"E12 {step}")
        return dict(exact=True,reference=ref,logs=proof,states=audit.KEYS)
    except (AssertionError,ValueError) as ex:
        return dict(exact=False,reference=ref,first=str(ex)[:200])


def physical(worker):
    # Simple physical competitor using the current joint speed only.
    class Velocity(worker.Lean):
        @worker.t.no_grad()
        def choose(self):
            check(self.arm=="L_physical" and len(self.queue)==self.width,"physical")
            v=worker.t.cat([row[1] for row in self.queue])[:,6:].norm(dim=1).reshape(self.width,512)
            chosen=self.buffer[self.idx%32]
            chosen.zero_()
            chosen.scatter_(1,worker.t.argsort(v,dim=1,descending=True,stable=True)[:,:128],True)
            self.world_steps+=62.5
            self.idx+=1
            self.queue.clear()
            return chosen.flatten()
    return Velocity


def configure(worker,spec):
    # The historical Scheduler resolves its arm before the Lean subclass
    # can set its mode. Only map the new periodic control during construction.
    from contextlib import ExitStack
    stack=ExitStack()
    if spec["arm"]=="period":
        check(spec["layout"]=="period","period layout")
        old=worker.behavior.mode
        stack.enter_context(patch.object(worker.behavior,"mode",
                            lambda name:"H" if name=="period" else old(name)))
    if spec["arm"]=="L_physical":
        stack.enter_context(patch.object(worker,"Lean",physical(worker)))
    return stack


def work(root,name):
    from tools import rf_fuse_train as worker
    worker.t.set_num_threads(1)
    spec=load(root/"specs"/(name+".json"))
    with configure(worker,spec):
        worker.train(root,name,spec)


def gpu_set():
    return sorted(int(u) for u in subprocess.check_output(
        ["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True).split() if u.isdigit())


def execute(root,cfg,name,task):
    check(design(root)==cfg,"pinned source changed")
    clock=root/"logs"/f"{name}-{task}.json"
    log=clock.with_suffix(".txt")
    if not clock.exists():
        other=gpu_set()
        runner=__file__ if task=="train" else ROOT/"tools/rf_fuse_train.py"
        print(time.time(),"start",name,task,"other GPU jobs",len(other),flush=True)
        with log.open("xb") as stream:
            begin=time.time()
            t0=time.monotonic()
            subprocess.run([sys.executable,"-B","-u",str(runner),str(root),name,str(task)],
                           check=True,stdout=stream,stderr=subprocess.STDOUT)
            seconds=time.monotonic()-t0
            end=time.time()
        save(clock,dict(started=begin,finished=end,seconds=seconds,log=digest(log),
                        other_before=len(other),other_after=len(gpu_set())))
    result=load(clock)
    check(result["log"]==digest(log),"timer")
    return result


def wave(root,cfg,name,spec):
    from tools import rf_behavior_eval as quality
    bind(root/"specs"/(name+".json"),spec)
    dest=root/"done"/(name+".json")
    record=root/"records"/(name+".json")
    if dest.exists():
        old=load(dest)
        check(old["record"]==digest(record) and old["spec"]==spec,"wave drift")
        return old
    training=execute(root,cfg,name,"train")
    r=load(record)
    check(r["spec"]==spec and r["proof"]==digest(root/"run"/name/"complete.json"),"training")
    result=dict(name=name,spec=spec,train_s=training["seconds"],record=digest(record),
                initial={s:t["init"] for s,t in r["learners"].items()},loop_s=r["loop_s"],
                steps=r["steps_all"],masks=r["masks"],warnings=r["warnings"],falls=r["falls"],
                shared=bool(training["other_before"] or training["other_after"]))
    if spec["updates"]==512:
        scores={}
        times={}
        files={}
        ext=0.
        for step in plan.POINTS:
            measured=execute(root,cfg,name,step)
            result["shared"]|=bool(measured["other_before"] or measured["other_after"])
            path=root/"scores"/f"{name}-{step}.json"
            scores[step]=quality.summarize(load(path),r,step)
            times[step]=measured["finished"]-training["started"]
            files[step]=digest(path)
            ext+=measured["seconds"]
        result.update(plan.quality(scores,times),eval_s=ext,score_files=files,scores=scores,ready=times)
    save(dest,result)
    print("verified",name,round(result["train_s"],2),result.get("confirmed"),flush=True)
    return load(dest)


def verify_inputs(root,cfg):
    for n in (1024,3072,4096):
        k=load(root/"results"/f"mass-{n}.json")
        check(all(k["summary"][a]["admissible"] for a in ("fixed","jt18","mv","mvjt")),"mass checks")
    for n in ("route-check","route-4096","route-mvjt"):
        v=load(root/"results"/(n+".json"))
        check(all(v["valid"].values()) and v["binary"]==cfg["binary"],"routing checks")
    check(load(root/"results/slots-audit.json")["exact"],"rejoin drift")
    check(load(root/"results/intervals.json")["median_overlap_ms"]>0,"no interval overlap")
    for k,spec in cfg["pilot"].items():
        check(load(root/"records"/(k+".json"))["spec"]==spec,"pilot configuration")


def stage(root,cfg,stage,jobs):
    results={}
    for name,spec in jobs.items():
        if name.startswith(stage+"-"):
            results[name.split("-",1)[1]]=wave(root,cfg,name,spec)
    check(all(r["initial"]==results["shared"]["initial"] for r in results.values()),"unmatched cohort")
    checks={}
    for k,v in results.items():
        if k=="shared":continue
        if v["spec"]["arm"]=="L_ratio":
            checks[k]=prove(root,stage+"-shared",stage+"-"+k)
        elif k.startswith("fast"):
            checks[k]=prove(root,stage+"-"+k[4:],stage+"-"+k)
    report=dict(times={k:v["train_s"] for k,v in results.items()},comparisons=checks)
    if stage.startswith("q"):
        report["decision"]={k:plan.compare_quality(results["best"],results[k])
                            for k in ("fine","low","period","random","physical","event","shared")}
        report["observed_other_jobs"]=any(v["shared"] for v in results.values())
    bind(root/"results"/(stage+"-audit.json"),report)
    return report


def run(root):
    cfg=design(root)
    bind(root/"plan.json",cfg)
    verify_inputs(root,cfg)
    print("registered",digest(root/"plan.json"),flush=True)
    proofs={k:prove(root,"pilot-ref",k) for k in cfg["pilot"] if k!="pilot-ref"}
    bind(root/"results/pilot-audit.json",proofs)
    check(all(v["exact"] for v in proofs.values()),"pilot divergence")
    print("verified pilots; waiting for frozen E12 comparison",flush=True)
    wait_for(root/"logs/control.rc")
    cross=load(root/"results/control.json")
    check(cross["exact"] and cross["signal_hashes"]==168 and
          cross["reference"]==digest(root.parent/"joint20/scores/f1-fine-512.json")
          and cross["source"]==cfg["pins"]["tools/rf_fuse_control.py"]
          and cross["line"]==cfg["pins"]["robofidelity/fuse_line.py"],"frozen E12 mismatch")
    print("verified frozen E12; waiting for accel20 successful closeout",flush=True)
    predecessor=root.parent/"accel20"
    wait_for(predecessor/"logs/queue.rc")
    done=load(predecessor/"results/complete.json")
    check(done["plan"]==cfg["dependencies"]["accel20/plan.json"] and
          set(done["done"])|set(done["skipped"])==set(load(predecessor/"plan.json")["order"]),"prior queue coverage")
    p,jobs=plan.cases()
    results={i:stage(root,cfg,f"s{i}",jobs) for i in (1,2)}
    exact={i:{k:v["exact"] for k,v in r["comparisons"].items()} for i,r in results.items()}
    pick=plan.select({i:r["times"] for i,r in results.items()},exact)
    long=plan.expand(pick)
    bind(root/"results/selection.json",dict(**pick,jobs=long,order=list(long)))
    print("selection",pick["winner"],len(long),flush=True)
    if long:
        print("waiting for both original long GPU campaigns to finish",flush=True)
        for name in ("behave18","balance20"):
            path=root.parent/name/"finished.json"
            wait_for(path)
            check(load(path)["waves"],"empty completion")
        for i in (1,2):
            report=stage(root,cfg,f"q{i}",long)
            check(report["comparisons"]["best"]["exact"],"long-run divergence")
    units={k:digest(root/"done"/(k+".json")) for k in (*jobs,*long)}
    bind(root/"results/complete.json",dict(plan=digest(root/"plan.json"),units=units,selected=pick,
         scope="engineering and conditional paired quality, no formal acceleration claim"))
    print("complete",len(units),flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"dedicated process")
    root=Path(sys.argv[1])
    if len(sys.argv)>2:
        check(load(root/"plan.json")==design(root) and sys.argv[3]=="train","trial binding")
        work(root,sys.argv[2])
    else:
        with (root/"logs/owner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            run(root)
