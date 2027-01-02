"""One to six concurrent Go2 jobs, with fixed-eight PPO tiles and policy-private scheduling."""
from __future__ import annotations

import gc
from pathlib import Path
import time

from robofidelity import fleet02 as jobspec
from tools import rf_online02 as original
from tools.rf_drift29 import receipt
from tools.rf_pool import read,sha,check,write
from tools.rf_reconcile26 import STEPS,signature

ROOT=Path(__file__).resolve().parents[1]
MODES=tuple(jobspec.SIZES)
ARMS=jobspec.RULES
REFERENCE={a:("sign02" if a=="reverse" else "arena02") for a in ARMS}
BARRIERS=("arena02","sign02","pipeline02","bsolo02")
REQUIRED=.05
MIN_PROJECTED=.03


def design(bindings):
    tasks={}
    for k,h in bindings.items():
        tasks["end-"+k]=dict(kind="end",cpu=True,batch=k,hold=[f"../{k}/lanes-complete.json#plan","==",h])
    tasks["compile"]=dict(kind="kernel",cpu=True,needs=list(tasks))
    def run(mode,n,turn,needs):
        return dict(kind="fleet",arm="priced",route="seven-small",cohort=1,mode=mode,updates=n,
                    rules=list(ARMS),seeds=list(jobspec.SEEDS),turn=turn,python="py42",needs=needs)
    for turn in (1,2):
        for mode in (MODES if turn==1 else MODES[::-1]):
            tasks[f"screen-{turn}-{mode}"]=run(mode,12,turn,["compile"])
    tasks["selection"]=dict(kind="selection",cpu=True,after=list(tasks))
    for turn in (1,2):
        for mode in (("winner","serial") if turn==1 else ("serial","winner")):
            tasks[f"confirm-{turn}-{mode}"]=run(mode,64,turn,["compile","selection"])
    tasks["report"]=dict(kind="report",cpu=True,after=list(tasks))
    return tasks


def jobs(root):
    fp={}
    for name in BARRIERS:
        d=root.parent/name
        h=sha(d/"plan.json")
        check(h==read(d/"registration.json")["plan"],"previous owner")
        fp[name]=h
    for arm in ARMS:
        d=root.parent/REFERENCE[arm]
        j=read(d/"registration.json")["jobs"][arm]
        check(j["seeds"]==list(jobspec.SEEDS) and j["rule"]==arm and j["interval"]==32
              and j["layout"]=="direct" and j["route"]=="seven-small","reference mode")
        for src in ("robofidelity/credit02.py","robofidelity/roll02.py","robofidelity/graph26.py",
                    "tools/rf_graph26.py","tools/rf_budget27.py","tools/rf_wide.py","tools/rf_online02.py"):
            check(sha(ROOT/src)==sha(d/"repo"/src),"numerical code drift")
    return design(fp)


def ended(root,j):
    d=root.parent/j["batch"]
    f=sha(d/"plan.json")
    end=read(d/"lanes-complete.json")
    check(f==j["hold"][2]==read(d/"registration.json")["plan"]==end["plan"],"upstream")
    missing=[]
    for arm,name in REFERENCE.items():
        if name==j["batch"]:
            for k in ("p1-"+arm,"p2-"+arm,"gate-"+arm,arm,arm+"-report"):
                if end["states"][k]!="done":
                    missing.append(k)
    return dict(eligible=not missing,source=f,missing_references=missing,terminal=sha(d/"lanes-complete.json"))


def train(root,folder,j,mode):
    import torch as t
    t.set_num_threads(1)
    started=time.time()
    tic=time.perf_counter()
    kernel=receipt(root,"compile")
    check(j["route"]==kernel["route"]=="seven-small" and j["arm"]=="priced"
          and j["seeds"]==list(jobspec.SEEDS) and j["rules"]==list(ARMS)
          and sha(root/"runs/compile/guarded.so")==kernel["binary"],"solver and roster")
    n=j["updates"]
    owner=jobspec.Owners()
    tasks=jobspec.schedule(mode,j["turn"],n)
    migration=jobspec.Migration(folder/"departure.pt")
    traces={a:{str(s):[] for s in jobspec.SEEDS} for a in ARMS}
    initial={a:{} for a in ARMS}
    snapshots={a:{str(s):{} for s in jobspec.SEEDS} for a in ARMS}
    temporary={str(jobspec.token(a,s)):traces[a][str(s)] for a in ARMS for s in jobspec.SEEDS}
    costs=[]
    sections=dict(rollout_s=0.,learn_s=0.,audit_s=0.)
    initialize=0.
    warnings=0
    spans=[]
    last={}
    for k,(order,count) in enumerate(tasks):
        if k==0 or mode!="refill":
            at=time.perf_counter()
            pool=jobspec.create(root,folder,j,order,owner)
            initialize+=pool.sync()-at
        else:
            migration.move(pool,owner,root,j,order,k)
        check([x["seed"] for x in pool.slot]==order and not pool.line,"private owners")
        for slot in pool.slot:
            arm,s=jobspec.identity(slot["seed"])
            init=[slot["init"],slot["schedule"]]
            check(initial[arm].setdefault(str(s),init)==init,"private start changed")
        for i in range(1,count+1):
            warnings+=jobspec.base.relay.step(pool,temporary,costs,sections)
            for pos,slot in enumerate(pool.slot):
                token=slot["seed"]
                arm,s=jobspec.identity(token)
                u=slot["update"]
                state=owner.state_for(token)
                seen=traces[arm][str(s)]
                check(u==len(seen)==state.updates and u<=n,"private clock")
                seen[-1]["allocation_state"]=signature(state.state())
                if u==n or n==512 and u in STEPS:
                    group=snapshots[arm][str(s)]
                    check(str(u) not in group,"double return")
                    group[str(u)]=jobspec.snapshot(pool,pos,n==512)
                    if u==n:
                        last[arm]=pool.sync()-tic
            if i%16==0 or i==count:
                print(mode,k,i,count,round(pool.sync()-tic,3),warnings,flush=True)
        spans.append(dict(order=order,updates=count,stop_s=pool.sync()-tic))
        if mode!="refill" or k==len(tasks)-1:
            del pool
            gc.collect()
    t.cuda.synchronize()
    inside=time.perf_counter()-tic
    check(set(last)==set(ARMS) and all(len(q)==n for q in temporary.values()) and
          all(initial[a]==initial[ARMS[0]] for a in ARMS),"complete trajectories")
    check(all(set(rows)==set(map(str,STEPS if n==512 else (n,))) for mapping in snapshots.values()
              for rows in mapping.values()),"all checkpoint times")
    export=owner.export(folder,traces)
    digests={}
    for a,trace in traces.items():
        path=folder/(a+"-trajectory.json")
        write(path,trace)
        digests[a]=sha(path)
    write(folder/"dispatch.json",dict(costs=costs,spans=spans,wire_ids="(arm_index+1)*10^7+seed"))
    work=len(temporary)*n*32*512
    check(sum(r["high"] for r in costs)*4==work and sum(r["attempts"] for r in costs)==40*work,
          "full solver workload")
    refills=sum(len(item["paused"]) for item in export.values())
    check(refills==(48 if mode=="refill" else 0),"suspension coverage")
    elapsed=time.perf_counter()-tic
    free,total=t.cuda.mem_get_info()
    return dict(eligible=True,mode=mode,width=jobspec.SIZES[mode],updates=n,work=work,
                started_worker=started,train_s=elapsed,inside_s=inside,setup_s=initialize,sections=sections,
                peak_torch=t.cuda.max_memory_allocated(),reserved_torch=t.cuda.max_memory_reserved(),
                device_bytes=total,free_at_end=free,initial=initial,snapshots=snapshots,last_checkpoint_s=last,
                allocation=export,trace=digests,dispatch=sha(folder/"dispatch.json"),swaps=refills,
                transfer=migration.times,high=work//4,steps=work*40,warnings=warnings,
                replays=sum(q["general"] for q in costs),formal_speedup=None)


def check_against_source(root,key):
    """Read the checked original trainers. No arm can hide a changed earlier row or state."""
    r=receipt(root,key)
    n=r["updates"]
    source=root/"runs"/key
    check(sha(source/"dispatch.json")==r["dispatch"] and n in (12,64,512),"batch output")
    diffs=[]
    proofs={}
    for a in ARMS:
        d=root.parent/REFERENCE[a]
        wanted=f"p1-{a}" if n==12 else a
        x=receipt(d,wanted)
        check(sha(source/(a+"-trajectory.json"))==r["trace"][a] and
              sha(source/(a+"-allocation.npz"))==r["allocation"][a]["digest"],"training evidence")
        expected=jobspec.base.relay.tracefile(d/"runs"/wanted,x)
        compare=read(source/(a+"-trajectory.json"))
        check(set(expected)==set(compare)==set(map(str,jobspec.SEEDS)),"roster changed")
        first=jobspec.base.relay.mismatch({s:q[:n] for s,q in expected.items()},compare)
        if first:
            diffs.append(dict(arm=a,tick=first["step"],reason=first))
        if x["initial"]!=r["initial"][a]:
            diffs.append(dict(arm=a,tick=0,reason="initial or schedule"))
        for s,points in r["snapshots"][a].items():
            for u,v in points.items():
                old=x["snapshots"][s][u]
                if n==512:
                    check(v["sha256"]==sha(source/"workers"/a/s/v["name"]),"weight binding")
                for field in (("actor","identity") if n==512 else ("actor",)):
                    if v[field]!=old[field]:
                        diffs.append(dict(arm=a,tick=int(u),seed=int(s),reason=field))
        if n==512:
            if x["allocator"]["per_id"]!=r["allocation"][a]["per_id"]:
                diffs.append(dict(arm=a,tick=None,reason="decision and proxy record"))
        proofs[a]=dict(algorithm=REFERENCE[a],source=x["plan"],key=wanted,trace=x["trace"],
                       training=sha(d/f"receipts/{wanted}.json"))
    diffs.sort(key=lambda x:x["tick"] if x["tick"] is not None else n+1)
    return dict(eligible=not diffs,first=diffs[0] if diffs else None,number_of_differences=len(diffs),
                sources=proofs,mode=r["mode"],work=r["work"],seconds_measured=r["seconds"],
                loop_s=r["inside_s"]-r["setup_s"],endpoints=r["last_checkpoint_s"],
                peak_torch=r["peak_torch"],swaps=r["swaps"])


def choose(measurements):
    """Select a whole layout. Both orders must improve over the complete six-job serial reference."""
    base=measurements.get("serial")
    if not base or len(base)!=2 or not all(x["eligible"] for x in base):
        return None,{}
    candidates={}
    for name,rows in measurements.items():
        if name=="serial" or len(rows)!=2 or not all(r["eligible"] for r in rows):
            continue
        check(all(a["work"]==b["work"] and a["seconds_measured"]>0 and b["seconds_measured"]>0
                  for a,b in zip(rows,base,strict=True)),"unequal workload")
        savings=[1-a["seconds_measured"]/b["seconds_measured"] for a,b in zip(rows,base,strict=True)]
        if min(savings)>=REQUIRED:
            candidates[name]=savings
    best=min(candidates,key=lambda k:(sum(r["seconds_measured"] for r in measurements[k]),k)) if candidates else None
    return best,candidates


def assess(root,j):
    first=j["kind"]=="selection"
    tag="screen" if first else "confirm"
    states={k:read(root/f"state/{k}.json")["state"] for k in j["after"]}
    pairs={}
    if first or states.get("selection")=="done":
        for mode in (MODES if first else ("serial","winner")):
            names=[f"{tag}-{turn}-{mode}" for turn in (1,2)]
            if not all(states[k]=="done" for k in names):
                continue
            rows=[check_against_source(root,k) for k in names]
            actual=rows[0]["mode"]
            check(all(v["mode"]==actual for v in rows) and actual not in pairs,"layout drift")
            pairs[actual]=rows
    best,passing=choose(pairs)
    fraction=prediction=None
    if not first and best is not None:
        check(best==receipt(root,"selection")["selected"],"a different layout was selected")
        prior=[receipt(root.parent/REFERENCE[a],a+"-report") for a in ARMS]
        fraction=sum(r["train_s"] for r in prior)/sum(r["wall_s"] for r in prior)
        check(0<fraction<1,"reference duration")
        prediction=min(passing[best])*fraction
    passes=best is not None and (first or prediction>=MIN_PROJECTED)
    return dict(eligible=passes,selected=best,by_layout=pairs,relative_savings=passing,states=states,
                prior_training_fraction=fraction,projected_fraction=prediction,formal_speedup=None)


def measure(root,folder,j):
    role=j["kind"]
    if role=="end":
        return ended(root,j)
    if role=="kernel":
        return original.iso.kernel(root,folder)
    if role=="fleet":
        mode=j["mode"]
        if mode=="winner":
            mode=receipt(root,"selection")["selected"]
        return train(root,folder,j,mode)
    check(role in ("selection","report"),"screen stage")
    result=assess(root,j)
    write(folder/"comparison.json",result)
    return result
