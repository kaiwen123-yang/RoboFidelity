"""New-cohort GPU training with private, randomized learning-value estimation and full captured E12."""
from __future__ import annotations

import gc
from pathlib import Path
import time
from unittest.mock import patch

from robofidelity import roll02,graph26
from tools import rf_budget27 as b, rf_anchor02 as control, rf_full27 as full,rf_isolate02 as iso
from tools import rf_review27 as stats,rf_long26 as fixed
from tools.rf_pool import read,write,sha,check
from tools.rf_reconcile26 import STEPS,signature
from tools.rf_drift29 import receipt

ROOT=Path(__file__).resolve().parents[1]
MAIN=("random","signed","physical","mixed","stable")
BLOCK={"arena02":1,"tempo02":1,"sign02":1,"move02":1,"testb02":2,"speedb02":2}
CYCLE={"arena02":32,"tempo02":8,"sign02":32,"move02":8,"testb02":32,"speedb02":8}


def arms(name):
    if name=="move02":
        return {"waves":("signed","waves"),"dynamic":("signed","dynamic")}
    if name=="sign02":
        return {k:(k,"direct") for k in ("reverse","magnitude")}
    return {k:(k,"direct") for k in (MAIN if BLOCK[name]==1 else MAIN[::-1])}


def design(name,reference,peer=None):
    block=BLOCK[name]
    ids=control.NEW[block]
    source=control.source(block)
    jobs={"compile":dict(kind="kernel",cpu=True,cohort=block,parent=source,reference=reference,peer=peer,
                         hold=[f"../{source}/lanes-complete.json#plan","==",reference])}
    group=arms(name)
    def spec(k,n):
        method,layout=group[k]
        return dict(kind="pilot" if n==12 else "train",seeds=list(ids),python="py42",
                    arm="priced",config=k,rule=method,interval=CYCLE[name],layout=layout,
                    updates=n,route="seven-small",cohort=block,needs=["compile"])
    for i,order in ((1,group),(2,reversed(group))):
        for k in order:
            jobs[f"p{i}-{k}"]=spec(k,12)
    for k in group:
        jobs["gate-"+k]=dict(kind="gate",cpu=True,config=k,needs=[f"p1-{k}",f"p2-{k}"])
    previous=[]
    for k in group:
        record=spec(k,512)
        record["needs"].append("gate-"+k)
        record["after"]=previous
        jobs[k]=record
        keys=[]
        for u in STEPS:
            key=f"{k}-u{u}"
            jobs[key]=dict(kind="judge",python="py40",source=k,cohort=block,step=u,needs=[k])
            keys.append(key)
        jobs[k+"-report"]=dict(kind="outcome",cpu=True,source=k,needs=[k,*keys])
        previous=[k+"-report"]
    jobs["report"]=dict(kind="summary",cpu=True,after=list(jobs))
    return jobs


def jobs(root):
    name=root.name
    block=BLOCK[name]
    peer={"move02":"tempo02","sign02":"arena02"}.get(name)
    def pinned(batch):
        d=root.parent/batch
        q=sha(d/"plan.json")
        check(q==read(d/"registration.json")["plan"],"bound registration")
        return q
    control.v3.validate(root)
    check(iso.binding(root.parent/"route27")==b.ROUTE,"frozen solver")
    return design(name,pinned(control.source(block)),
                  None if peer is None else dict(batch=peer,plan=pinned(peer)))


def setup(root,folder,j):
    src=iso.kernel(root,folder)
    reference=control.verified_source(root.parent,j["cohort"],j["reference"])
    check({int(s) for s in reference}==set(control.NEW[j["cohort"]]),"new initialization")
    # The worker sees only the initialization and schedule signatures. Never the V3 outcomes.
    initial={s:[r["initial"],r["schedule"]] for s,r in reference.items()}
    return dict(**src,initial=initial,reference=j["reference"],peer=j.get("peer"))


def arrange(pool,book,root,record,order,index,folder,transfer,slots):
    """Suspend eight learners to disk. Remove live estimator state before filling their slots."""
    import torch as t
    path=folder/"departure.pt"
    if index==1:
        begin=pool.sync()
        saved={}
        for i in range(8):
            old=pool.slot[i]
            s=old["seed"]
            slots[s]=dict(old)
            saved[s]=dict(state=graph26.take(pool,i),allocator=book.remove(s))
        t.save(saved,path)
        transfer.update(sha256=sha(path),bytes=path.stat().st_size,write_s=pool.sync()-begin)
        del saved
        begin=pool.sync()
        pool.line=list(order[:8])
        for i in range(8):
            b.new_seed(root,pool,i,record)
        transfer.update(fill_s=pool.sync()-begin)
    else:
        check(index==2 and sha(path)==transfer["sha256"],"immutable recovery source")
        begin=pool.sync()
        saved=t.load(path,map_location="cpu",weights_only=True)
        check(set(saved)==set(slots)==set(order[8:]),"departure identity")
        for i,s in enumerate(order[8:],8):
            pool.slot[i]=slots[s]
            graph26.restore(pool,i,saved[s]["state"])
            book.restore(s,saved[s]["allocator"],pool.slot[i]["update"])
        transfer.update(restore_s=pool.sync()-begin)


def train(root,folder,j,optimize=None,*,quota=128):
    import torch as t
    t.set_num_threads(1)
    start=time.time()
    tic=time.perf_counter()
    src=receipt(root,"compile")
    check(src["binary"]==sha(root/"runs/compile/guarded.so") and j["route"]==src["route"],"kernel")
    ids=j["seeds"]
    n=j["updates"]
    check(ids==list(control.NEW[j["cohort"]]) and n in (12,512),"cohort and budget")
    tasks=b.schedule(ids,j["layout"],n)
    keep=STEPS if n==512 else (n,)
    check(quota==j.get("fixed_quota",128),"signed quota")
    book=roll02.Book(ids,j["rule"],j["interval"],quota)
    factory=roll02.controller(book,optimize)
    path=folder/"workers"
    trace={str(s):[] for s in ids}
    snapshots={s:{} for s in trace}
    outputs,costs,windows={},[],[]
    phases=dict(rollout_s=0.,learn_s=0.,audit_s=0.)
    slots,transfer={},{}
    warn=0
    init=0.
    for i,(order,count) in enumerate(tasks):
        if i==0 or j["layout"]=="waves":
            mark=time.perf_counter()
            with patch.object(b.budget,"Demand",factory):
                pool=b.make(root,path,j,order,route=src["route"],table=None)
            init+=pool.sync()-mark
        else:
            arrange(pool,book,root,j,order,i,folder,transfer,slots)
        check([q["seed"] for q in pool.slot]==order and not pool.line,"actual membership")
        for step in range(count):
            warn+=b.relay.step(pool,trace,costs,phases)
            for pos,slot in enumerate(pool.slot):
                s=str(slot["seed"])
                u=slot["update"]
                check(len(trace[s])==u==book.state[int(s)].updates and u<=n,"private update")
                trace[s][-1]["allocation_state"]=signature(book.state[int(s)].state())
                if u in keep:
                    check(str(u) not in snapshots[s],"duplicate checkpoint")
                    item=pool.checkpoint(pos)
                    check(sha(path/s/item["name"])==item["sha256"] and len(item["identity"])==7,"state")
                    snapshots[s][str(u)]=item
                    if u==n:
                        outputs[s]=dict(returned_s=pool.sync()-tic,checkpoint=item)
            if (step+1)%16==0 or step+1==count:
                print(j["config"],j["layout"],i,step+1,count,round(pool.sync()-tic,3),warn,flush=True)
        windows.append(dict(seeds=order,steps=count,end_s=pool.sync()-tic))
        if j["layout"]=="waves":
            del pool
            gc.collect()
    t.cuda.synchronize()
    inside=time.perf_counter()-tic
    check(set(outputs)==trace.keys() and all(list(map(int,x))==list(keep) for x in snapshots.values()),
          "complete progress")
    initial={}
    for s in trace:
        a=read(path/s/"start.json")
        check(a["worlds"]==512 and a["seed"]==int(s) and len(trace[s])==n,"workload")
        initial[s]=[a["initial_sha256"],a["schedule_sha256"]]
    check(initial==src["initial"],"V3 schedule or initial conditions changed")
    work=n*24*32*512
    high=sum(r["high"] for r in costs)
    requested=100*high+20*(work-high)
    check(high*512==quota*work and sum(r["attempts"] for r in costs)==requested,"fixed physics amount")
    audit=book.export(folder/"allocation.npz",trace)
    write(folder/"trace.json",dict(trajectory=trace,costs=costs))
    h=sha(folder/"trace.json")
    write(folder/"physics.json",dict(allocator=j["rule"],refresh_actions=j["interval"],
          high_ms=.2,low_ms=1.,feedback_ms=2,layout=j["layout"],positions=quota,route=j["route"],
          step_limit=30,tolerance=[1e-7,1e-7],assignments=h,selector=audit["digest"],
          snapshot_points=list(keep),external_model=False))
    r=dict(eligible=True,inside_s=inside,started_worker=start,work=work,decisions=work,route=j["route"],
           phases=phases,initialized_s=init,layout=j["layout"],rollout_intervals=windows,initial=initial,
           transfer=transfer,checkpoints={s:{u:v["sha256"] for u,v in row.items()}
                                          for s,row in snapshots.items()},snapshots=snapshots,
           outputs=outputs,warnings=warn,high=high,requested_steps=requested,trace=h,
           physics=sha(folder/"physics.json"),calibration={},allocator=audit,
           solver_fallbacks={tier:sum(r["tier"][tier]["requested"] for r in costs) for tier in ("2","10")},
           replays=sum(r["general"] for r in costs),selector_ms=sum(r["selector_ms"] for r in costs),
           controller_host_s=sum(r["controller_s"] for r in costs),proxy_s=sum(r["proxy_s"] for r in costs),
           peak_torch_bytes=t.cuda.max_memory_allocated(),train_s=time.perf_counter()-tic)
    check(sum(r["solver_fallbacks"].values())==r["replays"],"fallback accounting")
    if n==512:
        first={s:rows[:12] for s,rows in trace.items()}
        diff=[]
        for i in (1,2):
            k=f"p{i}-"+j["config"]
            diff.append(b.relay.mismatch(b.relay.tracefile(root/"runs"/k,receipt(root,k)),first))
        r.update(exact_prefix=not any(diff),pilot_first=diff)
    return r


def match(root,key,other,ref):
    a,c=receipt(root,key),receipt(other,ref)
    r=b.compare(root/"runs"/key,a,other/"runs"/ref,c)
    same=a["allocator"]["per_id"]==c["allocator"]["per_id"]
    return dict(**{k:v for k,v in r.items() if k!="eligible"},
                eligible=r["eligible"] and same,same_decisions_and_proxy=same)


def peer(root,src):
    p=src["peer"]
    d=root.parent/p["batch"]
    check(iso.binding(d)==p["plan"],"peer plan")
    return d


def gate(root,j):
    a,c=j["needs"]
    result=match(root,a,root,c)
    if root.name=="move02":
        d=peer(root,receipt(root,"compile"))
        extra=match(root,a,d,"p1-signed")
        result.update(eligible=result["eligible"] and extra["eligible"],direct=extra)
    return result


def raw(root,key,u):
    k=f"{key}-u{u}"
    f=root/"runs"/k/"scores-rows.json"
    check(sha(f)==receipt(root,k)["raw"],"raw panel changed")
    items={(row["seed"],row["panel"]):fixed.normalized(row) for row in read(f)["rows"]}
    check(len(items)==72,"E12 case coverage")
    return items


def outcome(root,j):
    r=full.report(root,j)
    key=j["source"]
    tr=receipt(root,key)
    source=receipt(root,"compile")
    check(tr["allocator"]["digest"]==sha(root/"runs"/key/"allocation.npz"),"allocation evidence")
    if root.name=="move02":
        d=peer(root,source)
        x=match(root,key,d,"signed")
        changes=[]
        for u in STEPS:
            a,c=raw(root,key,u),raw(d,"signed",u)
            check(a.keys()==c.keys(),"same cases")
            changes.extend([u,*s] for s in a if a[s]!=c[s])
        r.update(eligible=r["eligible"] and x["eligible"] and not changes,direct_match=x,changed=changes)
    total={k:sum(row[k] for row in r["final"].values()) for k in ("strict","fall","nonfinite","joint_limit","warnings")}
    setup_s=tr["started_worker"]-tr["started"]
    pilots=sum(receipt(root,k)["seconds"] for k in ("compile",f"p1-{key}",f"p2-{key}",f"gate-{key}"))
    online=None if r["t6"] is None else r["t6"]+setup_s
    r.update(control=total,extra_training_seconds=0.,online_with_setup=online,validation_s=pilots,
             with_validation_s=None if online is None else online+pilots,peak=tr["peak_torch_bytes"],
             controller_host_s=tr["controller_host_s"],proxy_s=tr["proxy_s"],transfer=tr["transfer"],
             solver_fallbacks=tr["solver_fallbacks"],formal_speedup=None)
    return r


def paired(a,c):
    out={}
    for field,count in (("strict",960),("fall",1152)):
        def by_id(r):
            return [[100*r["final"][s][field]/count for s in sorted(r["final"])]]
        check(a["final"].keys()==c["final"].keys() and len(a["final"])==24,"same identities")
        out[field+"_pp"]=stats.summary(by_id(c),by_id(a))
    return out


def report(root,j):
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    valid={k:receipt(root,k+"-report") for k in arms(root.name) if states[k+"-report"]=="done"}
    if root.name=="sign02" and valid:
        d=peer(root,receipt(root,"compile"))
        for k in ("signed","random"):
            if read(d/f"state/{k}-report.json")["state"]=="done":
                valid[k]=receipt(d,k+"-report")
    table={k:{f:v[f] for f in ("n","retained","control","online_with_setup","with_validation_s",
                               "train_s","judge_s","wall_s","rate","high","work","solver_fallbacks",
                               "controller_host_s","proxy_s")} for k,v in valid.items()}
    contrasts={}
    for k in ("signed","stable"):
        if k in valid:
            for ref in valid:
                if ref!=k:
                    contrasts[k+"-vs-"+ref]=paired(valid[k],valid[ref])
    return dict(eligible=all(s=="done" for s in states.values()),methods=table,paired=contrasts,
                states=states,formal_speedup=None,scope="New development identities. No old timing denominator.")


def measure(root,folder,job):
    k=job["kind"]
    if k=="kernel":
        return setup(root,folder,job)
    if k in ("pilot","train"):
        return train(root,folder,job)
    if k=="gate":
        return gate(root,job)
    if k=="judge":
        with patch.object(full,"ROSTER",control.NEW[job["cohort"]]):
            return full.judge(root,folder,job)
    check(k in ("outcome","summary"),"unknown job")
    r=outcome(root,job) if k=="outcome" else report(root,job)
    write(folder/"comparison.json",r)
    return r
