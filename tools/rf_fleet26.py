"""Full factorial admission and order controls across G1 and Franka compatibility groups."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
import time
from unittest.mock import patch
from tools.rf_pool import check,read,sha

BASE="cdcc480314badba5de7ca4bad28430c864de0cddbfd75f13bb8f6d0d13f33bb6"
LAYOUTS=("independent","waves","sort","refill","both")
ROBOTS=("g1","panda")
WORK=(4,12,4,16,8,12,6,14,6,8,4,16)
ARRIVE=(0,0,0,0,0,0,2,2,4,4,8,8)
WORLDS=512
PARENT=448
PANEL=(2674101,2674102)


def inputs(root):
    source=root.parent/"platform26"
    check(sha(source/"plan.json")==BASE==read(source/"lanes-complete.json")["plan"],"parent completion")
    out={}
    for r in ROBOTS:
        for i in range(12):
            name=f"{r}-ppo-1-{2651001+i}"
            rec=read(source/"receipts"/(name+".json"))
            c=rec["checkpoints"][str(PARENT)]
            check(rec["eligible"] and rec["plan"]==BASE and sha(source/"runs"/name/f"u{PARENT}.pt")==c["sha256"],
                  "checkpoint")
            out[name]=c
    return out


def requests(block):
    return [dict(robot=r,seed=2670001+block*100+i+j*32,arrival=ARRIVE[i],
                 updates=WORK[i],parent=f"{r}-ppo-1-{2651001+(i if block==1 else 11-i)}")
            for j,r in enumerate(ROBOTS) for i in range(len(WORK))]


def design(sources):
    d={}
    for b in (1,2):
        gpu=[]
        refs=[]
        for m in (LAYOUTS if b==1 else LAYOUTS[::-1]):
            key=f"f{b}-{m}"
            gpu.append(key)
            d[key]=dict(kind="fleet",block=b,layout=m,worlds=WORLDS,
                        requests=requests(b),sources=sources)
            for robot in ROBOTS:
                for part in range(2):
                    score=f"score-{key}-{robot}-{part}"
                    refs.append(score)
                    d[score]=dict(kind="native",cpu=True,robot=robot,part=part,panels=list(PANEL),needs=[key])
        d[f"compare-{b}"]=dict(kind="contrast",cpu=True,block=b,needs=gpu+refs)
    return d


def jobs(root):
    return design(inputs(root))


def ready(queue,robot,tick,slots,layout):
    free=[i for i,z in enumerate(slots) if z is None]
    if len(free)!=len(slots) and layout in ("waves","sort"):
        return []
    arrived=[r for r in queue if r["robot"]==robot and r["arrival"]<=tick]
    if layout in ("sort","both"):
        arrived.sort(key=lambda x:(-x["updates"],x["arrival"],x["seed"]))
    return list(zip(free,arrived))


def fleet(root,folder,job):
    from tools.rf_cross_pool import Device,init,fingerprint
    from robofidelity import cross22 as lib
    from robofidelity.platform26 import residual
    import mujoco_warp as mw
    t=lib.t
    init("cuda")
    n,layout=job["worlds"],job["layout"]
    width=1 if layout=="independent" else 3
    then=time.perf_counter()
    clock=lambda:time.perf_counter()-then
    pools={r:lib.Cohort(Device(r,n*width,1),width,n,"cuda") for r in ROBOTS}
    t.cuda.synchronize()
    init_s=clock()
    pending=job["requests"].copy()
    target={x["seed"]:x for x in pending}
    ledger={}
    arrivals={}
    runs=[]
    physical=Counter()
    with patch.object(lib,"Task",residual()):
        for tick in range(sum(WORK)+max(ARRIVE)+2):
            for request in pending:
                if request["arrival"]==tick:
                    arrivals[request["seed"]]=clock()
            for robot,pool in pools.items():
                for idx,r in ready(pending,robot,tick,pool.people,layout):
                    pending.remove(r)
                    who=pool.admit(idx,r["seed"])
                    path=root.parent/"platform26/runs"/r["parent"]/f"u{PARENT}.pt"
                    ctl=job["sources"][r["parent"]]
                    check(sha(path)==ctl["sha256"],"changed controller")
                    ck=t.load(path,weights_only=True,map_location="cpu")
                    check(lib.digest(ck)==ctl["identity"] and ck["update"]==PARENT and ck["robot"]==robot,
                          "private continuation")
                    who.actor.load_state_dict(ck["actor"])
                    who.critic.load_state_dict(ck["critic"])
                    who.opt.load_state_dict(ck["adam"])
                    who.initial=lib.digest(who.actor.state_dict(),who.critic.state_dict(),who.opt.state_dict())
                    ledger[str(r["seed"])]=dict(robot=robot,requested=tick,slot=idx,arrival=r["arrival"],
                         began_s=clock(),wait_s=clock()-arrivals[r["seed"]],initial=who.initial,trace=[])
                # Empty worlds are reset to the same robot's keyframe before each update.
                # Their propagation still counts in executed work and warning totals.
                if not any(pool.people):
                    continue
                if not all(pool.people):
                    key=pool.plant.m.key(lib.keyframe(robot))
                    pool.reset.zero_()
                    for i,l in enumerate(pool.people):
                        if l is None:
                            sl=slice(i*n,(i+1)*n)
                            pool.reset[sl]=True
                            pool.zq[sl]=t.as_tensor(key.qpos,dtype=t.float32,device="cuda")
                            pool.zv[sl]=0.
                    pool.plant.reset(pool.reset,pool.zq,pool.zv)
                active=[x.task.seed for x in pool.people if x]
                t.cuda.synchronize()
                start=clock()
                values=pool.advance()
                t.cuda.synchronize()
                physical[robot]+=clock()-start
                runs.append(dict(robot=robot,tick=tick,members=active,elapsed_s=clock()-start,
                                 empty=width-len(active)))
                for idx,who in enumerate(pool.people):
                    if who is None:
                        continue
                    seed=who.task.seed
                    record=ledger[str(seed)]
                    check(all(int(z["step"])==(PARENT+who.update)*12 for z in who.opt.state.values()),"Adam")
                    record["trace"].append(dict(state=fingerprint(who),outcome=values[seed]))
                    if who.update==target[seed]["updates"]:
                        path=folder/f"{seed}.pt"
                        t.save({k:v.detach().cpu() for k,v in who.actor.state_dict().items()},path)
                        record.update(saved=sha(path),end_s=clock(),tick=tick)
                        pool.people[idx]=None
            if not pending and all(not any(pool.people) for pool in pools.values()):
                break
            if tick%8==0:
                print(layout,tick,len(pending),clock(),flush=True)
    t.cuda.synchronize()
    elapsed=clock()
    check(len(ledger)==24 and all(len(r["trace"])==target[int(k)]["updates"] and "saved" in r
                               for k,r in ledger.items()),"missing actor")
    warnings={r:dict(Counter(map(int,p.plant.warnings.cpu().reshape(-1).tolist()))) for r,p in pools.items()}
    cap=int(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS)
    eligible=all((int(k)&~cap)==0 for v in warnings.values() for k in v)
    return dict(eligible=eligible,init_s=init_s,wall_s=elapsed,warnings=warnings,
                requested_decisions=sum(WORK)*2*n*lib.ROLL,scheduled_decisions=len(runs)*width*n*lib.ROLL,
                physical_learning_s=dict(physical),trace=ledger,runs=runs,
                scope="Fresh GPU phase with 448-update CPU networks and moments, new RNG and 512 new worlds. Includes state audit and final save.")


def native(root,job):
    from robofidelity import cross22 as lib
    from robofidelity.platform26 import residual
    lib.t.set_num_threads(1)
    key=job["needs"][0]
    row=read(root/"receipts"/(key+".json"))
    robot=job["robot"]
    part=job["part"]
    names=sorted([s for s,r in row["trace"].items() if r["robot"]==robot])[part*6:part*6+6]
    check(len(names)==6,"judge group")
    out={}
    with patch.object(lib,"Task",residual()):
        for name in names:
            f=root/"runs"/key/(name+".pt")
            check(sha(f)==row["trace"][name]["saved"],"actor binding")
            a,_=lib.network(sum(lib.SIZES[robot])+3,lib.SIZES[robot][2],"cpu",int(name))
            a.load_state_dict(lib.t.load(f,map_location="cpu",weights_only=True))
            out[name]=[lib.evaluate(robot,a.eval(),p,48) for p in job["panels"]]
    return dict(eligible=True,scores=out,scope="Independent 1 ms CPU control check. GPU training time separate.")


def compare(root,job):
    q={k:read(root/"receipts"/(k+".json")) for k in job["needs"]}
    ref=f"f{job['block']}-independent"
    def scores(k):
        return {s:z for key,r in q.items() if key.startswith("score-"+k+"-") for s,z in r["scores"].items()}
    a=q[ref]
    master=scores(ref)
    check(len(master)==24,"reference coverage")
    result={}
    for layout in LAYOUTS:
        key=f"f{job['block']}-{layout}"
        candidate=q[key]
        check(a["requested_decisions"]==candidate["requested_decisions"],"work")
        differences=[]
        for seed,x in a["trace"].items():
            y=candidate["trace"][seed]
            if x["initial"]!=y["initial"]:
                differences.append([seed,0,"warm start"])
            for u,(left,right) in enumerate(zip(x["trace"],y["trace"],strict=True),1):
                if left!=right:
                    differences.append([seed,u,[k for k,v in left["state"].items() if right["state"][k]!=v],
                                       left["outcome"]!=right["outcome"]])
                    break
        judged=scores(key)
        check(judged.keys()==master.keys(),"panel coverage")
        delta=[seed for seed,x in master.items() if judged[seed]!=x]
        result[layout]=dict(first=differences[:1],changed=len(differences),judge_delta=delta,wall_s=candidate["wall_s"],
                 seconds=candidate["seconds"],empty=sum(r["empty"] for r in candidate["runs"]),
                 work=candidate["requested_decisions"],executed=candidate["scheduled_decisions"],
                 quality={robot:{m:sum(z[m] for seed,panels in judged.items() for z in panels
                             if a["trace"][seed]["robot"]==robot) for m in ("success","unsafe")} for robot in ROBOTS})
    return dict(eligible=all(not v["changed"] and not v["judge_delta"] for v in result.values()),result=result)


def measure(root,folder,job):
    if job["kind"]=="fleet":
        return fleet(root,folder,job)
    if job["kind"]=="native":
        return native(root,job)
    return compare(root,job)
