"""Registered 512-update Go2 campaigns. Original engines, no automatic promotion."""
from pathlib import Path
import os
import sys
import time
import json
import subprocess

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import read,write,sha,check
from tools.rf_six_report import qualify_row,passing

PREVIOUS="5f040c61cb220564cd012a1f002ac3972d729af30ac7c5e4c3d3e5efaa6a778a"
STEPS=tuple(range(64,513,64))
ARMS=("v24","v8","tile20","ref20","tile10","ref10","tile02","ref02","native02","native10","native20")
FILES="""tools/rf_long23.py tools/rf_worker23.py tools/rf_six_train.py tools/rf_six_evaluate.py
tools/rf_wide.py tools/rf_wide_eval.py tools/rf_six_report.py tools/rf_long_eval.py tools/rf_world_state.py
tools/rf_pool.py tools/rf_lanes.py tools/rf_cross_bench.py robofidelity/six.py robofidelity/rf_train.py
robofidelity/next22.py scripts/p08/v3_many.py scripts/p08/fast_vector.py scripts/p08/v2_batch.py
scripts/p08/v3_solver_test.py scripts/p07/gait.py scripts/p07/objectives.py scripts/p06/train.py
scripts/p06/support.py scripts/p03/cmd_common.py data/restart_cross/evaluation-repair.json""".split()


def recipe(arm):
    check(arm in ARMS,"arm")
    if arm.startswith("v"):
        return ("v3",.2,24 if arm=="v24" else 8)
    return ("native" if arm.startswith("native") else "tile",int(arm[-2:])/10,8 if arm.startswith("ref") else 24)


def design(root):
    tasks=[]
    jobs={}
    def add(key,job,needs):
        jobs[key]=job
        tasks.append(dict(id=key,lane=job["stage"],stage=job["stage"],asks=key,alone=True,tries=1,
                          run=["{bin}/py40","-B","-u","{repo}/tools/rf_long23.py","run","{root}",key],
                          needs=needs,done=f"receipts/{key}.json",ok=[["verified","==",True]]))
    for block in (1,2):
        first=2319001+(block-1)*24
        seeds=list(range(first,first+24))
        for arm in (ARMS if block==1 else reversed(ARMS)):
            parent=f"b{block}-{arm}"
            kind,dt,width=recipe(arm)
            add(parent,dict(stage="gpu",arm=arm,block=block,kind=kind,dt=dt,width=width,seeds=seeds),[])
            for step in STEPS:
                for i in range(3):
                    add(f"{parent}-e{step}-{i}",dict(stage="judge",arm=arm,block=block,parent=parent,
                        step=step,seeds=seeds[i*8:i*8+8]),[parent])
    return tasks,jobs


def plan(root):
    tasks,jobs=design(root)
    base=root.parent
    prior=base/"route22"
    check(read(prior/"lanes-complete.json")["plan"]==PREVIOUS==sha(prior/"plan.json"),"handoff")
    for label in ("smoke","v3smoke"):
        f=root/"pre"/(label+".json")
        r=read(f)
        check(r["mjwarp"]=="4.0.0" and r["policies"]==8 and
              r["raw"]==sha(f.with_name(label+"-rows.json")),"pilot")
    return dict(schema="rf.lanes.v1",root=str(root),repo=str(ROOT),names=dict(bin=str(base/"next22/bin")),
        capacity=dict(gpu=1,judge=1,cores=1),strict_edges=True,isolated_logs=True,
        deadline=None,gpu_idle_mib=512,gpu_after=["../route22/lanes-complete.json#plan","==",PREVIOUS],
        env=dict(CODEX_HOOK="0"),pins={k:sha(ROOT/k) for k in FILES},
        wrappers={n:sha(base/"next22/bin"/n)for n in ("py40","py42")},
        steps=STEPS,updates=512,worlds=512,actions=32,arms=ARMS,jobs=jobs,tasks=tasks,
        scope="Two balanced 24-policy blocks. Complete fixed-work training then E12. No mixed solver or B3 claim.")


def create(root):
    p=plan(root)
    check(not (root/"plan.json").exists(),"immutable plan")
    write(root/"plan.json",p)
    write(root/"registration.json",dict(plan=sha(root/"plan.json"),source=p["pins"],wrappers=p["wrappers"],
         previous=PREVIOUS,order=[k["id"]for k in p["tasks"]if k["lane"]=="gpu"],
         cohorts={k:v for k,v in p["jobs"].items()if v["stage"]=="gpu"},steps=STEPS,updates=512,
         deadline=None,judge_batches=528,scope=p["scope"],primary=["v24/v8","tile/ref within step"],
         quality=dict(total=816,each=256,max_falls=11,consecutive=2,max_loss_pp=2,fall_increase=0)))


def train(root,key,job,cmd):
    width=job["width"]
    path=root/"train"/key
    path.mkdir(parents=True,exist_ok=False)
    kids=[]
    begin=time.perf_counter()
    try:
        for i in range(0,24,width):
            args=[*cmd,"train",path/f"p{i//width}",job["kind"],job["dt"],512,*job["seeds"][i:i+width]]
            with (path/f"p{i//width}.log").open("xb") as log:
                kids.append(subprocess.Popen(list(map(str,args)),stdout=log,stderr=subprocess.STDOUT,cwd=ROOT))
    finally:
        codes=[p.wait()for p in kids]
    elapsed=time.perf_counter()-begin
    check(codes and not any(codes),"worker failure, see per-process logs")
    proofs={}
    windows=[]
    for i in range(0,24,width):
        base=path/f"p{i//width}"
        info=read(base/"complete.json")
        v3=job["kind"]=="v3"
        log=base/"blocks.jsonl"
        check(info["updates"]==512 and sha(log)==info["blocks_sha" if v3 else "blocks"],"training integrity")
        rows=[json.loads(l)for l in log.read_bytes().splitlines()]
        check(len(rows)==512 and all(r["update" if v3 else "tick"]==idx for idx,r in enumerate(rows,1)),"clock")
        clock="from_loop_s" if v3 else "elapsed"
        windows.append(rows[-1][clock]-rows[0][clock])
        seeds=job["seeds"][i:i+width]
        if v3:
            check(info["seeds"]==seeds and info["method"]=="high","V3 identity")
            check(all(r["physics_per_lane"]==r["update"]*16384*100 for r in rows),"substeps")
        else:
            check(all([z["seed"]for z in r["lanes"]]==seeds for r in rows),"wide identity")
        for seed in seeds:
            k=str(seed)
            src=base/k
            start=read(src/"start.json")
            ck={}
            for u in STEPS:
                digest=sha(src/f"update-{u:06d}.pt")
                line=rows[u-1]
                want=line["checkpoint"][k] if v3 else next(v["checkpoint"]["sha256"]for v in line["lanes"]if v["seed"]==seed)
                check(want==digest,"checkpoint")
                ck[u]=digest
            proofs[k]=dict(part=base.name,init=start["initial_sha256"],schedule=start["schedule_sha256"],ck=ck)
    check(len(proofs)==24,"coverage")
    return dict(seconds=elapsed,decisions=24*512*32*512,worker_window_s=max(windows),models=proofs)


def judge(root,key,job,cmd):
    parent=read(root/"receipts"/(job["parent"]+".json"))
    check(parent["verified"] and parent["plan"]==sha(root/"plan.json"),"training receipt")
    path=root/"eval"/(key+".json")
    begin=time.perf_counter()
    subprocess.run(list(map(str,[*cmd,"judge",root/"train"/job["parent"],path,job["step"],*job["seeds"]])),
                   cwd=ROOT,check=True)
    elapsed=time.perf_counter()-begin
    r=read(path)
    raw=path.with_name(key+"-rows.json")
    check(sha(raw)==r["raw"] and r["judge"]==sha(ROOT/"tools/rf_six_evaluate.py"),"frozen judge")
    rows=read(raw)["rows"]
    check(len(rows)==24 and sorted(v["seed"]for v in r["rows"])==job["seeds"],"panels")
    for x in rows:
        qualify_row(x)
    for v in r["rows"]:
        seed=v["seed"]
        group=[x for x in rows if x["seed"]==seed]
        check(len(group)==3 and {x["panel"]:x["strict"] for x in group}==v["panels"],"panel scores")
        check(all(sum(x["all384"][k]for x in group)==v[k]for k in ("fall","joint_limit","nonfinite","warnings")),"events")
        check(v["strict"]==sum(v["panels"].values()) and v["qualified"]==bool(passing(list(v["panels"].values()),v["fall"])
              and not v["joint_limit"] and not v["nonfinite"]),"qualification")
        check(v["update"]==job["step"] and v["checkpoint"]==parent["models"][str(seed)]["ck"][str(job["step"])],"weights")
    return dict(seconds=elapsed,score=sha(path),raw=r["raw"],rows=r["rows"])


def run(root,key):
    plan=read(root/"plan.json")
    h=sha(root/"plan.json")
    check(h==read(root/"registration.json")["plan"] and plan["deadline"] is None,"registration")
    job=plan["jobs"][key]
    version="py42" if job["stage"]=="gpu" and job["kind"]!="v3" else "py40"
    py=root.parent/"next22/bin"/version
    check(sha(py)==plan["wrappers"][version],"env")
    dest=root/"receipts"/(key+".json")
    check(not dest.exists(),"existing receipt")
    from tools.rf_pool import release
    release(root.parent/"next22/device")
    cmd=[py,"-B","-u",ROOT/"tools/rf_worker23.py"]
    started=time.time()
    result=(train if job["stage"]=="gpu" else judge)(root,key,job,cmd)
    result.update(job=job,id=key,plan=h,started=started,ended=time.time(),verified=True)
    write(dest,result)
    print(key,result["seconds"],flush=True)


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","scope")
    op,folder,*args=sys.argv[1:]
    check(op in ("create","run"),"mode")
    (create if op=="create" else run)(Path(folder).resolve(),*args)
