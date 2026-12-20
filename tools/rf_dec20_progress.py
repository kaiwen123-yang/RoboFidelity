"""Read-only Go2 audit. Run in the D54 repo with its pinned PYTHONPATH, GPU disabled.

No training, fresh evaluation, or access to the upload credential. The score and
checkpoint comparison functions are the registered ones. Freeze long prefixes at
320 irrespective of the amount of subsequent data. Results go to stdout.
"""
from pathlib import Path
import hashlib
import json
import os
import sys

POINTS = tuple(range(64,513,64))


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_bytes())


def saving(x,y):
    return 100*(1-x/y)


def pair(rows,method,ref):
    a=[rows[f"p{i}-{method}"] for i in (1,2)]
    b=[rows[f"p{i}-{ref}"] for i in (1,2)]
    return dict(delta_pct=[saving(x["train_s"],y["train_s"]) for x,y in zip(a,b)],
                pooled_pct=saving(sum(x["train_s"] for x in a),sum(y["train_s"] for y in b)),
                speedup=sum(y["train_s"] for y in b)/sum(x["train_s"] for x in a))


def inspect_prefix(root,name,init):
    from robofidelity.clock20 import GrayClock
    path=root/"run"/name
    data=(path/"blocks.jsonl").read_bytes().splitlines(keepends=True)[:320]
    check(len(data)==320 and data[-1].endswith(b"\n"),"not at checkpoint")
    records=list(map(json.loads,data))
    meta=read(path/"run.json")
    check(len(meta["seeds"])==8 and set(map(str,meta["seeds"]))==set(init),"cohort")
    clock=GrayClock(8)
    for s,values in init.items():
        start=read(path/s/"start.json")
        check(all(start[k]==v for k,v in values.items()),"unpaired initial state")
        with (path/s/"progress.jsonl").open("rb") as f:
            for k in range(1,321):
                item=json.loads(next(f))
                block=records[k-1]
                check(item["update"]==block["update"]==k and item["policy_decisions"]==16384*k
                      and item["optimizer_steps"]==32*k and item["feedback_steps"]==163840*k
                      and item["physics_steps"]==block["per_seed"][s] and item["counts"]==block["counts"][s],
                      "clock drift")
                if k%64==0:
                    check(sha(path/s/f"update-{k:06d}.pt")==item["checkpoint"]["sha256"]==
                          block["checkpoint"][s],"unbound checkpoint")
    chunks=[]
    last_sec=last_steps=0
    for i in POINTS[:5]:
        batch=records[i-64:i]
        mixed=fine=votes=hits=capped=0
        histogram=[0]*9
        for step in batch:
            check(len(step["choices"])==32,"rollout")
            for v,h in step["choices"]:
                check(len(h)==len(v)==8 and (clock.step(v)==h if name=="f1-gray" else h==[1]*8),"clock replay")
                mixed+=int(len(set(h))>1)
                histogram[sum(h)]+=1
                fine+=sum(h)
                votes+=sum(v)
                hits+=sum(k*y for k,y in zip(v,h))
                capped+=sum(k in (32,480) for k in v)
        total=batch[-1]["physical_steps"]
        sec=batch[-1]["from_loop_s"]
        check(total-last_steps==512*50*(64*32*8+fine),"world work")
        counts=[lane for step in batch for lane in step["counts"].values()]
        tally={k:sum(v[k] for v in counts) for k in ("falls","warn_any","joint_limit_events","complete")}
        chunks.append(dict(end=i,seconds=sec-last_sec,substeps=total-last_steps,high=fine,mixed=mixed,
                           votes=votes,votes_on_high=hits,at_clip_endpoints=capped,
                           high_lanes_histogram=histogram,**tally))
        last_sec,last_steps=sec,total
    return dict(rows_sha=hashlib.sha256(b"".join(data)).hexdigest(),run_sha=sha(path/"run.json"),
                falls_by_seed={s:sum(row["counts"][s]["falls"] for row in records) for s in init},
                blocks=chunks,seeds=meta["seeds"],variant=meta["source"]["variant"])


def evaluate(root,name,joint):
    from tools import rf_behavior_eval as score
    folder=root/("done" if joint else "analysis")
    src=folder/(name+".json")
    d=read(src)
    rec=root/"records"/src.name
    check(sha(rec)==d["record" if joint else "train"],"record hash")
    model=read(rec)
    if joint:
        start=read(root/"logs"/f"{name}-train.json")["started"]
    else:
        start=model["clock"]["started"]
    clocks={}
    results={}
    for u in POINTS:
        key=str(u)
        raw=root/"scores"/f"{name}-{u}.json"
        timing=root/"logs"/f"{name}-{u}.json" if joint else raw.with_suffix(".time")
        timer=read(timing)
        saved=d["scores"][key]
        check(sha(raw)==(d["score_files"][key] if joint else saved["score"]),"score hash")
        if joint:
            score.policies(root/"run"/name,model,u)
            check(timer["seconds"]==d["eval_s"][key],"time drift")
        else:
            check(sha(timing)==saved["timer"] and timer["score"]==saved["score"] and timer["rc"]==0,"receipt")
        scored=score.summarize(read(raw),model,u)
        check({str(s):v for s,v in scored.items()}==(saved if joint else saved["rows"]),"score drift")
        clocks[u]=timer["finished"]-start
        results[u]=scored
    checks={}
    for u,rows in results.items():
        tally={k:sum(row[k] for row in rows.values()) for k in ("passed","fall","joint_limit","nonfinite",
                  "straight","now","lag30","warnings","unfinished","before","settle","restart","exchange")}
        checks[u]=dict(tally,ready_s=clocks[u],hits=[s for s,t in rows.items() if t["attained"]])
    first={}
    for s in model["seeds"]:
        pairs=[u for u in POINTS[1:] if s in checks[u]["hits"] and s in checks[u-64]["hits"]]
        first[s]=dict(start=pairs[0]-64,confirm=pairs[0],ready_s=min(max(clocks[u-64],clocks[u]) for u in pairs)) if pairs else None
    train=d["train_s" if joint else "training_s"]
    ext=sum(d["eval_s"].values()) if joint else d["eval_s"]
    return dict(sha=sha(src),train=train,external_s=ext,accounted=train+ext,elapsed=max(clocks.values()),
                by_point=checks,first_pair=first,final=results[512],confirmed=sum(bool(v) for v in first.values()))


def run(base):
    import torch
    from tools import rf_joint_queue as jq,rf_accel_queue as aq
    torch.set_num_threads(1)
    j,a=base/"joint20",base/"accel20"
    check(jq.register(j)==read(j/"plan.json") and aq.plan(a)==read(a/"plan.json"),"registration")
    rows={}
    for k in jq.design.matrix():
        if not k.startswith("p"):continue
        r=read(j/"done"/(k+".json"))
        path=j/"records"/(k+".json")
        check(r["record"]==sha(path) and read(path)["trial"]==sha(j/"results"/path.name),"training receipt")
        timer=read(j/"logs"/(k+"-train.json"))
        check(r["train_s"]==timer["seconds"],"process time")
        rows[k]={v:r[v] for v in ("train_s","loop_s","fine_pct","substeps","mixed","grouped_calls","resets")}
        rows[k].update(started=timer["started"],finished=timer["finished"])
        rows[k]["record"]=r["record"]
    proofs={}
    for k in read(j/"results/promotion.json")["tests"]:
        ref=k[:3]+("protected" if k.endswith("tail") else "gray")
        proofs[k]=jq.compare(j,ref,k)["exact"]
    for k in ("shared","move","solo","fused"):
        ref="serial" if k=="shared" else "shared"
        proofs["layout-"+k]=aq.compare(a,"layout-"+ref,"layout-"+k)["exact"]
    check(all(proofs.values()) and len(proofs)==12,"identity")
    comparisons={m+"-vs-"+b:pair(rows,m,b) for m,b in [
        ("gray","groups"),("gray","fine"),("gray","period"),("gray","protected"),
        ("joint","gray"),("tail","protected"),("joint","fine"),("joint","period"),("period","fine")]}
    ref=read(j/"done/f1-fine.json")
    prefixes={k:inspect_prefix(j,"f1-"+k,ref["initial"]) for k in ("fine","gray")}
    check(prefixes["fine"]["seeds"]==prefixes["gray"]["seeds"],"permuted long seeds")
    completed={name:evaluate(base/folder,name,folder=="joint20") for folder,names in
        [("behave18",("c03-N_guard","c03-L_td")),("balance20",("b01-N_q50","b01-N_event")),
         ("joint20",("f1-fine",))] for name in names}
    layout={}
    for name in ("layout-shared","layout-serial","layout-fused","layout-move","layout-solo"):
        fn=a/"done"/(name+".json")
        info=read(fn)
        check(info==read(a/"results/layout-audit.json")["seconds"][name],"layout receipt")
        # Completion-file mtime on the original machine is an approximate interval boundary.
        layout[name]=dict(end=fn.stat().st_mtime,seconds=info["seconds"])
    return dict(scope="Frozen Dec 20 read-only audit; prefix only for gray; shared GPU",
                layout_intervals=layout,
                plans={k.name:sha(k/"plan.json") for k in (j,a)},short=rows,comparisons=comparisons,
                rechecked=proofs,prefixes=prefixes,completed=completed,
                layout_sha=sha(a/"results/layout-audit.json"))


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,allow_nan=False,separators=(",",":")))
