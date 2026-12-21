"""CPU-only reconstruction of the first registered Go2 long block on D54.

Read existing score files and retained tensors only. No simulation or training.
With tools/rf_dec20_progress.py available, run from the staged repo on PYTHONPATH.
"""
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import mean
from tools.rf_dec20_progress import evaluate, read, sha, check, POINTS

ARMS=("fine","gray","joint","period","protected","clock")
OLD={"behave18":("N_guard","L_td","N_td","L_guard","N_random","L_event","high"),
     "balance20":("N_q50","N_event","L_q50","N_guard","N_q25","L_random","N_full")}


def validate_tensors(root,seeds):
    """Check all tensor bytes, not just the actor or floating-point equality."""
    from tools import rf_behavior_audit as audit
    import torch
    def same(x,y):
        if type(x)!=type(y):return False
        if isinstance(x,torch.Tensor):
            return (x.dtype==y.dtype and x.shape==y.shape and torch.equal(
                x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8)))
        if isinstance(x,dict):
            return x.keys()==y.keys() and all(same(v,y[k]) for k,v in x.items())
        if isinstance(x,(list,tuple)):
            return len(x)==len(y) and all(same(a,b) for a,b in zip(x,y))
        return x==y
    dirs=[root/"run"/k for k in ("f1-gray","f1-joint")]
    records=[read(root/"records"/(k.name+".json")) for k in dirs]
    fields=0
    for seed in map(str,seeds):
        for u in (1,*POINTS):
            for d,record in zip(dirs,records):
                check(sha(d/seed/f"update-{u:06d}.pt")==record["learners"][seed]["checkpoints"][str(u)]["checkpoint"],
                      "checkpoint integrity")
            x,y=[audit.checkpoint(d/seed,u) for d in dirs]
            for k in audit.KEYS:
                check(same(x[k],y[k]),f"{seed} {u} {k}")
                fields+=1
    hashes=0
    for u in POINTS:
        x,y=[read(root/"scores"/f"{d.name}-{u}.json")["rows"] for d in dirs]
        for a,b in zip(x,y,strict=True):
            check(a["hashes"]==b["hashes"] and len(a["hashes"])==7,"trace mismatch")
            hashes+=len(a["hashes"])
    check(sha(dirs[0]/"masks.bin")==sha(dirs[1]/"masks.bin"),"mask")
    return dict(seed_checkpoints=fields//len(audit.KEYS),state_fields=fields,
                signal_hashes=hashes,keys=audit.KEYS,log_keys=audit.LOGKEYS,log_rows=len(seeds)*512)


def work(root,name,initial):
    d=read(root/"done"/(name+".json"))
    r=read(root/"records"/(name+".json"))
    f=root/"run"/name
    done=read(f/"complete.json")
    check(d["initial"]==initial and d["spec"]==r["spec"] and
          d["record"]==sha(root/"records"/(name+".json")) and
          r["trial"]==sha(root/"results"/(name+".json")) and
          r["masks"]==done["masks"]==sha(f/"masks.bin") and
          done["blocks"]==sha(f/"blocks.jsonl") and done["run"]==sha(f/"run.json"),"run binding")
    timer=read(root/"logs"/(name+"-train.json"))
    check(timer["log"]==sha(root/"logs"/(name+"-train.txt")) and timer["seconds"]==d["train_s"],"timer")
    blocks=[json.loads(s) for s in (f/"blocks.jsonl").read_bytes().splitlines()]
    check(len(blocks)==512 and len(initial)==8,"coverage")
    chunks=[]
    packed=bytearray()
    last=steps=0
    model_start=read(f/"run.json")["started"]
    for u in POINTS:
        rows=blocks[u-64:u]
        hist=[0]*9
        votes=hits=ends=0
        for b in rows:
            check(len(b["choices"])==32,"rollout length")
            for v,h in b["choices"]:
                check(len(v)==len(h)==8 and set(h)<={0,1},"private decisions")
                hist[sum(h)]+=1
                votes+=sum(v)
                hits+=sum(m*flag for m,flag in zip(v,h))
                ends+=sum(m in (32,480) for m in v)
                packed.extend(h)
        work=25600*(8*64*32+sum(i*v for i,v in enumerate(hist)))
        now=rows[-1]["from_loop_s"]
        check(rows[-1]["physical_steps"]-steps==work,"work")
        chunks.append(dict(end=u,loop_s=now-last,steps=work,lanes_high=hist,
                           approx_end_epoch=model_start+rows[-1]["from_process_s"],
                           votes=votes,high_votes=hits,at_clip_endpoints=ends))
        steps+=work
        last=now
    check(hashlib.sha256(packed).hexdigest()==r["masks"] and steps==d["substeps"] and
          sum(sum(c["lanes_high"][1:8]) for c in chunks)==d["mixed"] and
          16384+d["mixed"]==d["grouped_calls"] and abs(last-d["loop_s"])<1e-6,"trace")
    return dict(train_start=timer["started"],train_finish=timer["finished"],seed_ids=d["seeds"],
                inputs=sha(f/"run.json"),prefix=chunks,steps=steps,mask=r["masks"],mixed=d["mixed"],
                high_pct=d["fine_pct"],grouped=d["grouped_calls"],loop_s=last,
                train_falls=sum(v["counts"]["falls"] for v in r["learners"].values()))


def throughput(row):
    # These timestamps are observations after the 512-round train, not counterfactual stops.
    arrivals=sorted(x["ready_s"] for x in row["first_pair"].values() if x is not None)
    return dict(arrivals_s=arrivals,per_observed_h=3600*len(arrivals)/row["elapsed"],
                end_hits=len(row["by_point"][512]["hits"]),failed=8-len(arrivals))


def export(base):
    import torch
    from tools import rf_joint_queue as j,rf_accel_queue as a,rf_fuse_queue as f
    torch.set_num_threads(1)
    joint=base/"joint20"
    accel=base/"accel20"
    fuse=base/"fuse20"
    for d,design in [(joint,j.register),(accel,a.plan),(fuse,f.design)]:
        check(read(d/"plan.json")==design(d),"active registration")
    results={}
    first=read(joint/"done/f1-fine.json")["initial"]
    ledger=read(joint/"upload/verified.json")
    for key in ARMS:
        name="f1-"+key
        result=evaluate(joint,name,True)
        result.update(work(joint,name,first))
        proof=ledger["assets"][name+".zip"]
        check(proof["downloaded"] and ledger["waves"][name]["record"]==sha(joint/"records"/(name+".json")),
              "publication")
        result.update(throughput(result),archive=dict(id=proof["id"],sha=proof["sha256"],verified=proof["verified"]))
        results[key]=result
    # Common window on observed (not simulated) confirmation time. Unconfirmed lanes stay censored.
    horizon=min(r["elapsed"] for r in results.values())
    for row in results.values():
        row["restricted_mean_s"]=mean(min(horizon,t["ready_s"]) if t else horizon for t in row["first_pair"].values())
        row["delivered_at_horizon"]=sum(t<=horizon for t in row["arrivals_s"])
    direct=j.compare(joint,"f1-gray","f1-joint")
    check(direct["exact"],str(direct))
    exact=validate_tensors(joint,results["fine"]["seed_ids"])
    layouts={k:a.compare(accel,"layout-serial" if k=="shared" else "layout-shared","layout-"+k)["exact"]
             for k in ("shared","move","solo","fused")}
    pilots={k:f.prove(fuse,"pilot-ref",k)["exact"] for k in read(fuse/"plan.json")["pilot"] if k!="pilot-ref"}
    check(all(layouts.values()) and all(pilots.values()),"pilot")
    raw=read(fuse/"results/control.json")
    check(raw["exact"] and raw["raw"]["rows"]==read(joint/"scores/f1-fine-512.json")["rows"]
          and raw["reference"]==sha(joint/"scores/f1-fine-512.json"),"frozen replay")
    older={}
    for folder,names in OLD.items():
        for name in names:
            k=("c03-" if folder=="behave18" else "b01-")+name
            z=evaluate(base/folder,k,False)
            terminal=z["by_point"][512]
            older[k]=dict(sha=z["sha"],confirmed=z["confirmed"],passed=terminal["passed"],
                         fall=terminal["fall"],hits=terminal["hits"],accounted=z["accounted"],
                         seeds={s:[v["passed"],v["fall"]] for s,v in z["final"].items()})
    # Original wrapper creation-to-exit horizons can include waiting between processes.
    # For context only. Never subtract these intervals directly from training time.
    probe_windows={}
    for k in ("mass","linecheck","probe","route","trace","pilot","streams","streams2","control"):
        rc=fuse/"logs"/(k+".rc")
        probe_windows[k]=dict(start=rc.with_suffix(".bash").stat().st_mtime,
                              end=rc.stat().st_mtime,rc=int(rc.read_text()))
    return dict(schema="rf.go2.block1.review.1",scope="Dec 21 shared GPU, one matched long block",
                probe_windows=probe_windows,
        plans={p.name:sha(p/"plan.json") for p in (joint,accel,fuse)},common_window=horizon,
        block1=results,prior=older,exact=exact,layout=layouts,pilot=pilots,control_sha=sha(fuse/"results/control.json"))


if __name__=="__main__":
    check(os.environ.get("CODEX_HOOK")=="0" and os.environ.get("CUDA_VISIBLE_DEVICES")=="-1","CPU only")
    print(json.dumps(export(Path(sys.argv[1])),sort_keys=True,separators=(",",":"),allow_nan=False))
