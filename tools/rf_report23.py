"""Read receipts on CPU, retain all warnings and the first observed divergence."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.rf_pool import read,sha,write,check
from tools.rf_long23 import STEPS,ARMS
from tools.rf_cross_bench import signature

GPU="6799d9f5b342d03b86b3fd1d20bd6ef77258ea6a68c02ce7716de3a16b98c808"
CPU="21fae203b088598f6bc8e88b22d8a7b7a2b2ab26396035eb76b7f32fe7803ed6"
FIELDS=("mean_reward","speed_mae","abs_lateral","heading_mae","grad_norm","actor_delta",
        "actor_loss","critic_loss","auxiliary_loss","counts","totals","physics_steps",
        "optimizer_steps","policy_decisions","feedback_steps","curvature_rad2","bonus","first_warning")


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def robot_summary(root):
    spec=read(root/"cpu.json")
    terminal=read(root/"lanes-complete.json")
    check(sha(root/"cpu.json")==terminal["plan"]==CPU,"CPU scope")
    grouped={}
    for name,cfg in spec["experiments"].items():
        if terminal["states"][name]!="done":
            continue
        d=read(root/"results"/(name+".json"))
        run=root/"run"/name
        check(d["plan"]==CPU and d["finished"] and d["seed"]==cfg["seed"]
              and d["robot"]==cfg["robot"] and d["ms"]==cfg["ms"],"CPU identity")
        check(sha(run/"progress.jsonl")==d["progress"] and
              len((run/"progress.jsonl").read_text().splitlines())==512,"CPU updates")
        for u in spec["assessment"]["points"]:
            check(sha(run/f"u{u}.pt")==d["checkpoints"][str(u)]["sha256"],"CPU checkpoint")
        assessments=[d["zero"],d["initial_eval"],*[d["scores"][str(u)] for u in spec["assessment"]["points"]]]
        check(all(v["scenario"]==spec["assessment"]["seed"] and v["trials"]==48 and
                  v["step_ms"]==1 for v in assessments),"held out")
        grouped.setdefault(f"{d['robot']}-{d['ms']}",[]).append(dict(seed=d["seed"],initial=d["initial"],
            success=[a["success"] for a in assessments],unsafe=[a["unsafe"] for a in assessments],
            process_s=d["wall_s"],assessment_s=d["eval_s"],source=sha(root/"results"/(name+".json"))))
    for robot in ("g1","panda"):
        a,b=[{z["seed"]:z for z in grouped.get(f"{robot}-{ms}",[])} for ms in (1,2)]
        for k in a.keys()&b.keys():
            check(a[k]["initial"]==b[k]["initial"] and a[k]["success"][:2]==b[k]["success"][:2],"paired control")
    complete=sum(map(len,grouped.values()))==48
    write(root/"report.json",dict(plan=CPU,complete=complete,states=terminal["states"],by_arm=grouped,
        n=48,columns=["zero","initial",*spec["assessment"]["points"]],
        scope="Same 48 scenes repeated per seed. No Go2 or GPU credit."))


def receipt(root,key):
    r=read(root/"receipts"/(key+".json"))
    check(r["id"]==key and r["plan"]==GPU and r["verified"],"unverified receipt")
    return r


def state_digest(root,key):
    r=receipt(root,key)
    job=r["job"]
    v3=job["kind"]=="v3"
    traces={}
    for i in range(24//job["width"]):
        base=root/"train"/key/f"p{i}"
        steps=[json.loads(z) for z in (base/"blocks.jsonl").read_bytes().splitlines()]
        check(len(steps)==512 and sha(base/"blocks.jsonl")==read(base/"complete.json")["blocks_sha" if v3 else "blocks"],"blocks")
        for s,model in r["models"].items():
            if model["part"]!=base.name:
                continue
            path=base/s
            if v3:
                rec=read(path/"result.json")
                check(rec["training_complete"] and rec["optimizer_steps"]==512*32,"V3 finish")
                log=[json.loads(l) for l in (path/"progress.jsonl").read_bytes().splitlines()]
                check(len(log)==512 and sha(path/"progress.jsonl")==read(base/"complete.json")["log_sha"][s],"V3 log")
                rows=[{k:x[k]for k in FIELDS}for x in log]
                flags=sum(x["counts"]["warn_any"] for x in log)
            else:
                log=[next(x for x in v["lanes"]if str(x["seed"])==s)for v in steps]
                rows=[{k:x[k]for k in x if k!="checkpoint"}for x in log]
                flags=sum(x["warned"]for x in log)
            snapshots={}
            for u in STEPS:
                step=str(u)
                ck=path/f"update-{u:06d}.pt"
                check(sha(ck)==model["ck"][step],"checkpoint drift")
                snapshots[step]=signature(ck) if v3 else log[u-1]["checkpoint"]["identity"]
                check(len(snapshots[step])==(9 if v3 else 7),"state fields")
            traces[s]=dict(initial=model["init"],schedule=model["schedule"],snapshots=snapshots,
                            trace=[digest(z)for z in rows],warnings=flags)
    check(len(traces)==24,"coverage")
    return dict(key=key,models=traces,receipt=sha(root/"receipts"/(key+".json")))


def compare(a,b):
    check(a.keys()==b.keys() and a,"paired ids")
    changes=[]
    for s,x in a.items():
        y=b[s]
        start=[k for k in ("initial","schedule") if x[k]!=y[k]]
        line=next((j for j,(v,w) in enumerate(zip(x["trace"],y["trace"],strict=True),1) if v!=w),None)
        bad=next(((u,k) for u in STEPS for k,v in x["snapshots"][str(u)].items()
                   if v!=y["snapshots"][str(u)][k]),None)
        if start or line or bad:
            changes.append(dict(seed=int(s),start=start,first_update=line,first_state=bad))
    return dict(exact=not changes,matches=len(a)-len(changes),differences=changes)


def qualify(panels):
    previous=set()
    confirmed={}
    history=[]
    for step in STEPS:
        trials=panels[step]
        check(len(trials)==24 and len({v["seed"]for v in trials})==24,"unique learners")
        hit={v["seed"] for v in trials if v["qualified"]}
        for seed in hit & previous:
            confirmed.setdefault(seed,step)
        history.append(dict(step=step,passing=sorted(hit),pair=sorted(hit & previous),
            total_confirmed=len(confirmed),strict=sum(v["strict"]for v in trials),
            fall=sum(v["fall"]for v in trials),joint_limit=sum(v["joint_limit"]for v in trials),
            invalid=sum(v["nonfinite"]for v in trials),warnings=sum(v["warnings"]for v in trials)))
        previous=hit
    return confirmed,history


def cost(root,key):
    train=receipt(root,key)
    panels={}
    clocks={}
    judge_s=0.
    for step in STEPS:
        panels[step]=[]
        for part in range(3):
            k=f"{key}-e{step}-{part}"
            r=receipt(root,k)
            check(r["job"]["parent"]==key and r["job"]["step"]==step,"wrong parent")
            check(sha(root/"eval"/(k+".json"))==r["score"],"score")
            for x in r["rows"]:
                check(x["checkpoint"]==train["models"][str(x["seed"])]["ck"][str(step)],"checkpoint")
                clocks[step,x["seed"]]=r["ended"]-train["started"]
            panels[step].extend(r["rows"])
            judge_s+=r["seconds"]
    confirmed,history=qualify(panels)
    # Post-training evaluation only. No counterfactual estimate of early stopping.
    elapsed=max(clocks.values())
    times=sorted(clocks[u,s] for s,u in confirmed.items())
    return dict(arm=key,training_s=train["seconds"],eval_s=judge_s,actual_s=elapsed,
                decisions_s=train["decisions"]/train["seconds"],confirmed=confirmed,
                delivery_s=times,history=history,qualified_gpu_h=len(times)*3600/elapsed,
                terminal_retained=len(set(confirmed)&set(history[-1]["passing"])))


def contrast(ref,test):
    n=min(len(ref["delivery_s"]),len(test["delivery_s"]))
    a,b=ref["history"][-1],test["history"][-1]
    loss=(a["strict"]-b["strict"])/(960*24)*100
    quality=loss<=2 and b["fall"]<=a["fall"] and b["total_confirmed"]>=a["total_confirmed"] and not (b["invalid"] or b["joint_limit"])
    limit=min(ref["actual_s"],test["actual_s"])
    def rmst(r):
        return (sum(min(limit,t)for t in r["delivery_s"])+(24-len(r["delivery_s"]))*limit)/24
    return dict(train_ratio=ref["training_s"]/test["training_s"],same_count=n,
                quality_guard=quality,loss_pp=loss,rmst_window_s=limit,restricted_means_s=[rmst(ref),rmst(test)],
                times_to_n_s=[ref["delivery_s"][n-1],test["delivery_s"][n-1]] if n else None,
                time_gain=ref["delivery_s"][n-1]/test["delivery_s"][n-1] if n and quality else None,
                throughput_gain=test["qualified_gpu_h"]/ref["qualified_gpu_h"] if n and quality else None)


def block_summary(root,block):
    prefix=f"b{block}-"
    data={arm:cost(root,prefix+arm)for arm in ARMS}
    states={arm:read(root/"audit"/(prefix+arm+".json"))["models"]for arm in ARMS}
    pairs={}
    for ref,test in [("v8","v24")]+[("ref"+dt,layout+dt)for dt in ("02","10","20") for layout in ("tile","native")]:
        identity=compare(states[ref],states[test])
        z=contrast(data[ref],data[test])
        if not identity["exact"]:
            z["time_gain"]=z["throughput_gain"]=None
        pairs[test]=dict(ref=ref,identity=identity,**z)
    return dict(arms=data,pairs=pairs,clock="cold training through actual retrospective E12 return",
                step_comparisons={k:contrast(data["tile02"],data[k]) for k in ("tile10","tile20")},
                B3_over_B1=None,B3_over_B2=None)


def follow(root):
    cpu=root.parent/"long23cpu"
    check(sha(root/"plan.json")==GPU and sha(cpu/"cpu.json")==CPU,"jobs")
    while True:
        if (cpu/"lanes-complete.json").exists() and not (cpu/"report.json").exists():
            robot_summary(cpu)
        for b in (1,2):
            for arm in ARMS:
                k=f"b{b}-{arm}"
                dst=root/"audit"/(k+".json")
                if not dst.exists() and (root/"receipts"/(k+".json")).exists():
                    write(dst,state_digest(root,k))
                out=root/"scores"/(k+".json")
                if not out.exists() and all((root/f"receipts/{k}-e{u}-{i}.json").exists()for u in STEPS for i in range(3)):
                    write(out,cost(root,k))
            block=root/f"block{b}.json"
            if not block.exists() and all((root/f"scores/b{b}-{a}.json").exists()for a in ARMS):
                write(block,block_summary(root,b))
        if (root/"lanes-complete.json").exists() and (cpu/"report.json").exists():
            end=read(root/"lanes-complete.json")
            check(end["plan"]==GPU,"terminal plan")
            blocks={str(i):read(root/f"block{i}.json")for i in (1,2)if (root/f"block{i}.json").exists()}
            write(root/"report.json",dict(plan=GPU,states=end["states"],blocks=blocks,
                complete=len(blocks)==2 and all(x=="done"for x in end["states"].values()),
                cpu_complete=read(cpu/"report.json")["complete"],B3_over_B1=None,B3_over_B2=None))
            return
        time.sleep(30)


if __name__=="__main__":
    check(__debug__ and os.getenv("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    follow(Path(sys.argv[1]).resolve())
