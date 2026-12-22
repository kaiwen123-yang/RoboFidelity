"""Shared resources across different robot tasks, physical batches only within a compatible robot."""
from pathlib import Path
from collections import Counter
import json
import os
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from robofidelity.cross22 import Cohort,Native,ROLL,t,model,check,digest,keyframe,mj
from tools.rf_pool import write,sha


class Device:
    def __init__(self,robot,n,ms):
        import mujoco_warp as mw
        import warp as wp
        check(mw.__version__==mj.__version__=="4.2.0" and wp.__version__=="1.20.0","stack")
        self.robot,self.n,self.ms=robot,n,ms
        self.sub=20//ms
        self.m=model(robot,ms)
        self.wp,self.mw=wp,mw
        wm=mw.put_model(self.m)
        wm.opt.deterministic=mw.DeterminismType.CONSTRAINT
        wd=mw.make_data(self.m,nworld=n,nconmax=48,njmax=224)
        self.wm,self.wd=wm,wd
        self.q,self.v,self.u,self.f,self.warm,self.time,self.overflow=[wp.to_torch(z) for z in
            (wd.qpos,wd.qvel,wd.ctrl,wd.xfrc_applied,wd.qacc_warmstart,wd.time,wd.overflow)]
        self.bits=wp.zeros(n,dtype=wp.bool)
        self.mask=wp.to_torch(self.bits)
        key=self.m.key(keyframe(robot))
        self.q.copy_(t.as_tensor(key.qpos,device="cuda",dtype=t.float32))
        self.u.copy_(t.as_tensor(key.ctrl,device="cuda",dtype=t.float32))
        for _ in range(2):mw.step(wm,wd)
        wp.synchronize()
        with wp.ScopedCapture() as cap:
            for _ in range(self.sub):mw.step(wm,wd)
        self.graph=cap.graph
        self.mask.fill_(True)
        mw.reset_data(wm,wd,self.bits)

    def reset(self,mask,q,v):
        self.mask.copy_(mask)
        self.mw.reset_data(self.wm,self.wd,self.bits)
        self.q[mask]=q[mask];self.v[mask]=v[mask];self.f[mask]=0.

    def step(self,u,force):
        self.u.copy_(u)
        if self.robot=="g1":self.f[:,1,:2]=force
        self.overflow.zero_()
        self.wp.capture_launch(self.graph)
        # Keep capacity, solver and line-search events in separate counters.
        if not hasattr(self,"warnings"):self.warnings=t.zeros_like(self.overflow,dtype=t.int64)
        self.warnings.bitwise_or_(self.overflow.long())


def init(device):
    t.set_num_threads(1)
    if device=="cuda":
        import warp as wp
        wp.config.log_level=wp.LOG_WARNING
        wp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
        wp.init();wp.set_device("cuda:0")
        t.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        t.backends.cuda.matmul.allow_tf32=False


def fingerprint(actor):
    a=actor.task
    sl=a.sl
    p=a.plant
    if isinstance(p,Device):
        carry=[p.q[sl],p.v[sl],p.u[sl],p.f[sl],p.warm[sl],p.time[sl]]
    else:
        carry=[t.from_numpy(v.copy())for d in p.d[sl] for v in (d.qpos,d.qvel,d.ctrl,d.xfrc_applied,d.qacc_warmstart)]
        carry.append([d.time for d in p.d[sl]])
    state=actor.snapshot()
    return dict(learner=digest(state["actor"],state["critic"]),adam=digest(state["adam"]),
                rng=digest(state["rng"]),task=digest(a.age,a.episode,a.prev,a.kick),
                physics=digest(carry),updates=actor.update)


def requests(first,scale):
    return [(robot,first+100*i+j,arrive*scale,updates*scale)
            for i,robot in enumerate(("g1","panda"))
            for j,(arrive,updates)in enumerate(((0,1),(0,4),(1,2),(2,3),(3,2),(4,2)))]


def run(dest,device,layout,first,worlds,scale):
    check(not dest.exists() and layout in ("independent","fixed","dynamic"),"output")
    init(device)
    started=time.perf_counter()
    width=1 if layout=="independent" else 2
    maker=Device if device=="cuda" else Native
    pools={r:Cohort(maker(r,width*worlds,2),width,worlds,device) for r in ("g1","panda")}
    req=requests(first,scale)
    end={s:u for r,s,a,u in req}
    actions=[]
    pending={s:(r,a)for r,s,a,_ in req}
    ledger={}
    clocks=Counter()
    init_s=time.perf_counter()-started
    def since():return time.perf_counter()-started
    for tick in range(sum(end.values())+1):
        for r,pool in pools.items():
            # In fixed mode a new wave cannot use a partially occupied batch.
            if layout=="fixed" and any(pool.people):continue
            queue=[k for k,(kind,arrival) in pending.items() if kind==r and arrival<=tick]
            if layout=="dynamic":queue.sort(key=lambda k:(-end[k],k))
            if layout=="fixed" and len(queue)<width and sum(kind==r for kind,a in pending.values())>=width:continue
            for slot in range(width):
                if pool.people[slot] is None and queue:
                    k=queue.pop(0);_,arrival=pending.pop(k)
                    who=pool.admit(slot,k)
                    ledger[str(k)]=dict(robot=r,init=who.initial,arrival=arrival,admission=tick,
                                        slot=slot,admit_s=since(),trace=[])
        # Service both ready compatibility groups once per logical barrier.
        for robot in sorted(pools,key=lambda k:(clocks[k],k)):
            pool=pools[robot]
            live=[x for x in pool.people if x]
            if not live:continue
            before=since()
            logs=pool.advance()
            elapsed=since()-before
            clocks[robot]+=elapsed
            actions.append(dict(tick=tick,robot=robot,members=[x.task.seed for x in live],
                                idle=width-len(live),duration=elapsed))
            for slot,x in enumerate(pool.people):
                if not x:continue
                s=x.task.seed
                row=ledger[str(s)]
                row["trace"].append(dict(state=fingerprint(x),outcome=logs[s]))
                if x.update==end[s]:
                    row.update(finish=tick,finish_s=since())
                    pool.people[slot]=None
        if not pending and not any(any(p.people) for p in pools.values()):break
    check(set(map(int,ledger))==set(end) and all(len(v["trace"])==end[int(s)]for s,v in ledger.items()),"coverage")
    warnings={}
    if device=="cuda":
        t.cuda.synchronize()
        for r,pool in pools.items():warnings[r]=dict(Counter(map(int,pool.plant.warnings.cpu().flatten().tolist())))
    wall=since()
    write(dest,dict(source=sha(Path(__file__)),layout=layout,device=device,worlds=worlds,scale=scale,first=first,
        init_s=init_s,wall_s=wall,logical_steps=sum(end.values())*ROLL*worlds,
        executed_steps=len(actions)*width*ROLL*worlds,service=actions,records=ledger,warnings=warnings,
        scope="Fixed simulation budgets and logical arrivals. Complete audit included. No E12 or B3 credit."))


def compare(files,dest):
    groups=[json.loads(f.read_bytes()) for f in files]
    base=groups[0]
    check([g["layout"]for g in groups]==["independent","fixed","dynamic"],"order")
    out={}
    for other in groups:
        check(all(base[k]==other[k]for k in ("device","worlds","scale","first","logical_steps")),"budget")
        check(base["records"].keys()==other["records"].keys(),"membership")
        mismatch=[]
        for s,row in base["records"].items():
            check(row["init"]==other["records"][s]["init"],"initialization")
            for u,(a,b)in enumerate(zip(row["trace"],other["records"][s]["trace"],strict=True),1):
                if a!=b:
                    mismatch.append(dict(seed=s,update=u,fields=[k for k,v in a["state"].items()if v!=b["state"][k]],
                                         log=[k for k,v in a["outcome"].items()if v!=b["outcome"][k]]))
                    break
        out[other["layout"]]=dict(wall_s=other["wall_s"],logical=other["logical_steps"],
            executed=other["executed_steps"],idle=sum(a["idle"]for a in other["service"]),
            mismatches=mismatch,exact=not mismatch,warnings=other["warnings"])
    write(dest,dict(results=out,digests=[sha(f)for f in files],passed=all(r["exact"]for r in out.values())))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0","isolation")
    if sys.argv[1]=="compare":
        compare([Path(f)for f in sys.argv[3:]],Path(sys.argv[2]))
    else:
        run(Path(sys.argv[2]),sys.argv[1],sys.argv[3],*map(int,sys.argv[4:7]))
