"""CPU-only readback of the second public-clock cohort and matched scheduling bounds.
Writes JSON to stdout. No updates or simulated controls. Run with repo on PYTHONPATH.
"""
from pathlib import Path
import os
import json
import sys
import hashlib

PREFIX=448


def bounds(rows,window):
    """Optimistic lower bound even if within-window action identities may change.
    The all-high intersection has size <= min(q); the high union >= max(q).
    Nested service reaches both bounds simultaneously ignoring order/debt.
    """
    if not rows or window<1 or len(rows)%window:raise ValueError("window")
    mixed=serial=0
    for i in range(0,len(rows),window):
        q=list(map(sum,zip(*rows[i:i+window],strict=True)))
        mixed+=max(q)-min(q)
        serial+=50*window+100*max(q)-50*min(q)
    return dict(mixed=mixed,serial=serial)


def service(rows):
    hist=[0]*9
    for r in rows:
        if len(r)!=8 or not set(r)<={0,1}:raise ValueError("bad mask")
        hist[sum(r)]+=1
    split=sum(hist[1:8])
    serial=50*hist[0]+100*hist[8]+150*split
    relaxed={w:bounds(rows,w) for w in (1,4,16,32,128,2048)}
    assert relaxed[1]==dict(mixed=split,serial=serial)
    assert all(r["mixed"]<=split and r["serial"]<=serial for r in relaxed.values())
    return dict(hist=hist,mixed=split,serial=serial,minimum=relaxed,
                high=list(map(sum,zip(*rows,strict=True))))


def inspect(j,name,expected,n):
    from robofidelity.clock20 import PublicClock,GrayClock
    from tools.rf_dec20_progress import read,sha,check
    run=j/"run"/name
    lines=(run/"blocks.jsonl").read_bytes().splitlines(keepends=True)[:n]
    check(len(lines)==n and lines[-1].endswith(b"\n"),"prefix")
    data=list(map(json.loads,lines))
    seeds=read(run/"run.json")["seeds"]
    check(set(map(str,seeds))==set(expected),"ids")
    for s in map(str,seeds):
        identity=read(run/s/"start.json")
        check(all(identity[k]==v for k,v in expected[s].items()),"unmatched start")
        with (run/s/"progress.jsonl").open("rb") as f:
            for i,block in enumerate(data,1):
                r=json.loads(next(f))
                check(r["update"]==block["update"]==i and r["policy_decisions"]==i*16384
                      and r["feedback_steps"]==i*163840 and r["optimizer_steps"]==i*32
                      and r["physics_steps"]==block["per_seed"][s] and r["counts"]==block["counts"][s],
                      "clocks")
                if i%64==0:
                    check(block["checkpoint"][s]==r["checkpoint"]["sha256"]==
                          sha(run/s/f"update-{i:06d}.pt"),"snapshot")
    arm=name.split("-")[1]
    clock=PublicClock(8) if arm=="clock" else GrayClock(8) if arm in ("gray","joint") else None
    masks=[]
    votes=[]
    for b in data:
        for t,(v,h) in enumerate(b["choices"]):
            if clock:wanted=clock.step(v)
            elif arm=="protected":wanted=[x>=8+16*((13*t)%32) for x in v]
            else:wanted=[arm=="fine" or (arm=="period" and t%4==0)]*8
            check(h==wanted,"decision")
            votes.append(v)
            masks.append(h)
        if clock:check(clock.debt==b["debt"] and clock.forced==b["forced"],"rounding")
    check(len(masks)==n*32,"ticks")
    packed=bytes(x for r in masks for x in r)
    with (run/"masks.bin").open("rb") as f:check(packed==f.read(len(packed)),"mask receipt")
    r=service(masks)
    per_seed={str(s):25600*(n*32+c) for s,c in zip(seeds,r["high"],strict=True)}
    check(per_seed==data[-1]["per_seed"] and sum(per_seed.values())==data[-1]["physical_steps"],"work")
    parts=[]
    for idx in range(0,n,64):
        start=idx*32
        local=service(masks[start:start+2048])
        parts.append(dict(end=idx+64,high=local["high"],mixed=local["mixed"],
            min32=local["minimum"][32]["mixed"],serial=local["serial"],
            seconds=data[idx+63]["from_loop_s"]-(data[idx-1]["from_loop_s"] if idx else 0),
            at_cap=[sum(x==480 for x in col) for col in zip(*votes[start:start+2048])]))
    return dict(**r,updates=n,seed_ids=seeds,parts=parts,world_steps=sum(per_seed.values()),
                prefix=hashlib.sha256(b"".join(lines)).hexdigest(),mask=hashlib.sha256(packed).hexdigest(),
                forced=clock.forced if clock else None)


def audit(base):
    from tools import rf_dec21_review as old,rf_cost_queue as q,rf_cost_preflight as pre
    from tools.rf_dec20_progress import read,sha,check,evaluate
    from tools.rf_behavior_campaign import pins
    import torch
    torch.set_num_threads(1)
    original=old.export(base)
    j=base/"joint20"
    cost=base/"cost21"
    q.guard(cost,q.design(cost))
    q.check(all(q.old.prove(cost,"pilot-serial",f"pilot-{k}")["exact"]
                for k in ("dual","auto","rounded","shape")) and pre.compare_peers(cost)["exact"],"pilots")
    frozen=read(cost/"results/control.json")
    check(frozen["raw"]["rows"]==read(j/"scores/f1-fine-512.json")["rows"],"frozen replay")
    previous={}
    for k,name in (("behave18","c03-N_event"),("balance20","b01-N_random")):
        p=base/k
        pins(p,read(p/"design.json"))
        previous[name]=evaluate(p,name,False)
    rows={}
    for name in ["f1-"+a for a in old.ARMS]+["f2-clock","f2-protected"]:
        init=read(j/"done"/(name[:3]+("fine" if name.startswith("f1") else "clock")+".json"))["initial"]
        n=PREFIX if name=="f2-protected" else 512
        result=inspect(j,name,init,n)
        if n==512:
            d=read(j/"done"/(name+".json"))
            check(d["substeps"]==result["world_steps"] and result["mixed"]==d["mixed"],"totals")
            if name=="f2-clock":
                row=evaluate(j,name,True)
                row.update(old.work(j,name,init))
                row.update(old.throughput(row))
                ledger=read(j/"upload/verified.json")
                archive=ledger["assets"][name+".zip"]
                check(archive["downloaded"] and ledger["waves"][name]["record"]==d["record"],"publication")
                result["archive"]=dict(id=archive["id"],sha=archive["sha256"],verified=archive["verified"])
            else:row=original["block1"][name[3:]]
            check(row["confirmed"]==d["sustained"] and
                  abs(row["accounted"]-d["total_s"])<1e-5 and result["mask"]==row["mask"],"reconstruction")
            result.update({k:row[k] for k in ("train","external_s","accounted","elapsed",
                          "arrivals_s","confirmed","end_hits","final","sha","by_point")})
            result["passes"]={u:{s:[v["passed"],v["fall"],v["attained"]] for s,v in by.items()}
                              for u,by in d["scores"].items()}
        rows[name]=result
    return dict(schema="rf.dec21.clock.v1",rows=rows,previous=previous,exact=original["exact"],
                frozen_policy_control=sha(cost/"results/control.json"),
                plans=dict(original["plans"],cost21=sha(cost/"plan.json")),
                pilots=dict(accel20=original["layout"],fuse20=original["pilot"],cost21=read(cost/"results/gates.json")),
                scope="Shared D54. Second block contains just one complete branch and one prefix. "
                      "Minimum split counts relax causal placement and debt. No speed inference from counts.")


if __name__=="__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="-1" and os.environ["CODEX_HOOK"]=="0"
    print(json.dumps(audit(Path(sys.argv[1])),separators=(",",":"),sort_keys=True,allow_nan=False))
