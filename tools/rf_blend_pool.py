"""Cooperative Go2 PPO with private logical time, state and random streams.
Full state is materialized only at a completed update barrier. No stale samples.
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from p08 import v3_many as vm
from tools import rf_six_train as frozen,rf_blend_exec as native
from tools.rf_speed_trace import t,wp,check,save,load,digest,fit,gpu,init
from robofidelity import deep21,roster21
from tools.rf_behavior_audit import LOGKEYS

VARS=("serial","plan","clock","horizon","phase","heading","gyro_err","reference","last","previous")
CARRY=("qpos","qvel","qacc","qacc_warmstart","time","ctrl","xfrc_applied")
W=512


def fingerprint(x):
    h=hashlib.sha256()
    def add(v):
        if isinstance(v,t.Tensor):
            h.update(str((str(v.dtype),list(v.shape))).encode())
            h.update(v.detach().contiguous().cpu().numpy().tobytes())
        elif isinstance(v,dict):
            for k in sorted(v,key=str):add(k);add(v[k])
        elif isinstance(v,(list,tuple)):
            for z in v:add(z)
        else:h.update(repr(v).encode()+b"|")
    add(x)
    return h.hexdigest()


def build(report,engine):
    # Obtain the verified V3 per-learner computation graph without touching disk sources.
    src=inspect.getsource(vm._make_lane)
    anchor="    exec(compile(src,"
    check(src.count(anchor)==1,"V3 adaptation")
    scope=dict(vars(vm))
    exec(compile(src.split(anchor)[0]+"    return src,ns\n","<blend-adapter>","exec"),scope)
    src,ns=scope["_make_lane"](report)
    src=frozen.adapt(src)
    def change(a,b):
        nonlocal src
        check(src.count(a)==1,"unexpected source "+a[:40])
        src=src.replace(a,b)
    change("RoboFidelity-six-v1","RoboFidelity-roster-v1")
    change("    save(out/'start.json',start)","    if not _schedule.resume:save(out/'start.json',start)")
    change("    for update in range(1,total_updates+1):","""    _first = _schedule.begin(locals())
    if _first:
        previous_boot,prior_done,totals,first_warning=_schedule.continuation
    for update in range(_first+1,total_updates+1):""")
    change("        if update==1:\n            def _mb(","        if update==_first+1:\n            def _mb(")
    change("        _v2.load(update,","        _v2.load(update-_first,")
    change("physics_steps=N*_schedule.world_steps","physics_steps=update*32*50*(N+_schedule.quota)")
    change("        _completed(out,update,row)","        _schedule.end(locals())")
    ns.update(_schedule=engine,_risk=engine)
    exec(compile(src,"<blend-private-lane>","exec"),ns)
    return ns["_lane"],hashlib.sha256(src.encode()).hexdigest()


class Client:
    def __init__(self,desc,sim,cfg,folder,source,snapshot):
        self.seed=desc.seed
        self.quota=desc.quota
        self.arm="budget"+str(self.quota)
        self.cohort=8
        self.target=desc.rounds
        self.saved=snapshot
        self.resume=snapshot is not None
        self.local=0
        self.frames=[]
        self.records=[]
        self.path=folder/str(self.seed)
        self.path.mkdir(exist_ok=self.resume)
        self.rng=t.Generator(device="cuda").manual_seed(7128222+self.seed)
        self.buf={k:t.zeros_like(wp.to_torch(getattr(sim.data,k))[:W]) for k in CARRY}
        self.buf["qpos"].copy_(sim.q0)
        self.buf["qvel"].copy_(sim.v0)
        self.trace=SimpleNamespace(tr=t.zeros((10,W,4),device="cuda"),xy=t.zeros((10,W,2),device="cuda"))
        self.view=SimpleNamespace(q=self.buf["qpos"],v=self.buf["qvel"],u=self.buf["ctrl"],wp=self.trace,
                                  neutral=sim.neutral,q0=sim.q0,v0=sim.v0,scale=sim.scale)
        self.report=vm.Report(True,True,False)
        make,self.lane_hash=build(self.report,self)
        self.lane=make(self.path,source,"coupled",self.seed,self.view,cfg,dict(source=source),
                       self.target,False,source)
        self.proposal=next(self.lane)

    def observe(self,*args):
        # The policy-specific allocator is evaluated exactly once below, before grouping.
        pass

    @t.no_grad()
    def begin(self,ctx):
        if not self.resume:return 0
        state=self.saved
        check(state["seed"]==self.seed and state["quota"]==self.quota and state["lane"]==self.lane_hash
              and state["initial"]==ctx["initial_weights"] and state["target"]==self.target,"snapshot owner")
        for k in ("actor","critic","aux","optimizer"):ctx[k].load_state_dict(state[k])
        ctx["logstd"].copy_(state["logstd"])
        ctx["generator"].set_state(state["noise"])
        self.rng.set_state(state["budget_rng"])
        check(t.equal(ctx["cpu_rng"],state["cpu_rng"]),"seed replay")
        for k in VARS:ctx[k].copy_(state["variables"][k])
        ctx["history"].hist.copy_(state["feet"])
        ctx["history"].last.copy_(state["sign"])
        ctx["shaping"].held.copy_(state["held"])
        for k,v in self.buf.items():v.copy_(state["carry"][k])
        self.trace.xy.copy_(state["xy"]);self.trace.tr.copy_(state["tr"])
        self.continuation=(state["boot"].cuda(),state["prior_done"].cuda(),state["totals"],state["warning"])
        self.local=state["update"]
        self.saved=None
        return self.local

    @t.no_grad()
    def end(self,ctx):
        u=ctx["update"]
        row=ctx["row"]
        check(u==self.local+1 and row["optimizer_steps"]==32*u and row["physics_steps"]==
              u*32*50*(W+self.quota) and len(self.frames)==32,"private clocks")
        self.local=u
        state=dict(seed=self.seed,target=self.target,quota=self.quota,update=u,lane=self.lane_hash,
              initial=ctx["initial_weights"],actor=ctx["actor"].state_dict(),critic=ctx["critic"].state_dict(),
              aux=ctx["aux"].state_dict(),logstd=ctx["logstd"].detach(),optimizer=ctx["optimizer"].state_dict(),
              noise=ctx["generator"].get_state(),cpu_rng=ctx["cpu_rng"],budget_rng=self.rng.get_state(),
              variables={k:ctx[k] for k in VARS},feet=ctx["history"].hist,sign=ctx["history"].last,
              held=ctx["shaping"].held,carry=self.buf,xy=self.trace.xy,tr=self.trace.tr,
              boot=ctx["previous_boot"],prior_done=ctx["prior_done"],totals=ctx["totals"],warning=ctx["first_warning"])
        self.latest=state
        digests={k:fingerprint(v) for k,v in state.items()}
        self.record=dict(update=u,seed=self.seed,state=digests,fields={k:row[k] for k in LOGKEYS},
                         frames=fingerprint(self.frames),quota=self.quota)
        self.frames.clear()

    def choose(self):
        # Private draw order is independent of the physical slot and the other clients.
        scores=t.rand(W,generator=self.rng,device="cuda")
        if self.seed%2:
            scores=scores*.0001+self.view.v[:,6:].square().sum(1)
        ids=t.argsort(scores,stable=True,descending=True)
        return t.zeros(W,device="cuda",dtype=t.bool).scatter_(0,ids[:self.quota],True)


def wire(client,sim,sl,into):
    for k,v in client.buf.items():
        a=wp.to_torch(getattr(sim.data,k))[sl]
        if into:a.copy_(v)
        else:v.copy_(a)


def block(sim,clients):
    slices=[slice(i*W,(i+1)*W) for i in range(len(clients))]
    check(len(clients)*W==sim.n,"batch")
    for c,sl in zip(clients,slices,strict=True):
        if c.proposal is None:c.proposal=next(c.lane)
        wire(c,sim,sl,True)
    k=sum(c.quota for c in clients)
    for j in range(32):
        with t.no_grad():
            args=[t.cat(z) for z in zip(*(c.proposal for c in clients),strict=True)]
            mask=t.stack([c.choose() for c in clients])
            t._assert_async((mask.sum(1)==t.tensor([c.quota for c in clients],device="cuda")).all(),"budget")
            if hasattr(sim,"hint"):sim.hint=k
            up,fall,bad,invalid,warn=sim.execute(*args,mask.flatten())
            for i,(c,sl) in enumerate(zip(clients,slices,strict=True)):
                c.view.q.copy_(sim.q[sl]);c.view.v.copy_(sim.v[sl]);c.view.u.copy_(sim.u[sl])
                c.trace.tr.copy_(sim.wp.tr[:,sl]);c.trace.xy.copy_(sim.wp.xy[:,sl])
                c.frames.append((mask[i].clone(),c.trace.tr.clone(),c.trace.xy.clone(),c.view.q.clone(),
                                 c.view.v.clone(),c.view.u.clone(),warn[sl].clone(),fall[sl].clone(),bad[sl].clone()))
        reset=[c.lane.send((up[sl],fall[sl],bad[sl],warn[sl],(c.local*32+j+1)*10))
               for c,sl in zip(clients,slices,strict=True)]
        with t.no_grad():
            failed,*flags=t.stack([invalid.any(),*[m.any() for m in reset]]).tolist()
            check(not failed,"nonfinite physics")
            if any(flags):
                joint=t.cat(reset)
                q,v=sim.q.clone(),sim.v.clone()
                sim.reset(joint)
                check(bool((((sim.q==q).all(1)&(sim.v==v).all(1))|joint).all()),"reset isolation")
                for c,sl in zip(clients,slices,strict=True):
                    c.view.q.copy_(sim.q[sl]);c.view.v.copy_(sim.v[sl])
            if j==31:
                for c,sl in zip(clients,slices,strict=True):wire(c,sim,sl,False)
        for c,flag in zip(clients,flags,strict=True):
            c.proposal=c.lane.send(flag)
    check(all(c.proposal is None for c in clients),"barrier")
    for c in clients:
        if c.local==c.target:
            try:next(c.lane)
            except StopIteration as done:
                check(done.value["training_complete"] and done.value["seed"]==c.seed,"terminal state")
            else:raise ValueError("unfinished task")
    return k


def run(root,label,mode,first,scale,part,layout):
    start=time.monotonic()
    base,cfg=init()
    path=root/"pool"/label
    path.mkdir(parents=True,exist_ok=part=="restore")
    pool=roster21.Pool(roster21.requests(first,scale,mode!="fifo"),policy=mode)
    clients={}
    records={}
    before=[]
    checkpoint=path/"handoff.pt"
    stage=None
    if part=="restore":
        receipt=load(path/"handoff.json")
        check(receipt["sha"]==digest(checkpoint) and receipt["source"]==digest(__file__),"handoff")
        stage=t.load(checkpoint,map_location="cpu",weights_only=True)
        check(stage["args"]==[mode,first,scale,layout],"handoff parameters")
        pool.restore(stage["history"])
        records=stage["records"]
        before=stage["timing"]
    source=digest(__file__)
    with fit.physics(gpu,base,"fixed") as counts,deep21.install("roundjt") as details:
        factory=native.implementation(root,layout) if layout!="olddual" else native.last.implement(root,layout)
        sim=factory(4096,cfg,"split")
        while not pool.complete():
            batch=pool.admit()
            tic=time.monotonic()
            for s in batch:
                if s not in clients:
                    payload=stage["clients"].get(s) if stage is not None else None
                    check(bool(pool.done[s])==(payload is not None),"missing continuation")
                    if payload is not None:
                        for k,v in payload.items():
                            check(fingerprint(v)==records[str(s)][-1]["state"][k],"restored "+k)
                    clients[s]=Client(pool.tasks[s],sim,cfg,path,source,payload)
            k=block(sim,[clients[s] for s in batch])
            pool.commit(batch)
            for s in batch:
                c=clients[s]
                check(c.local==pool.done[s],"clock")
                records.setdefault(str(s),[]).append(c.record)
                if c.local==c.target:
                    c.lane.close()
                    del clients[s]
            before.append(dict(high=k,wall_s=time.monotonic()-tic))
            print("barrier",label,len(pool.history),k,batch,flush=True)
            if part=="pause" and len(pool.history)==scale:
                state=dict(args=[mode,first,scale,layout],history=pool.history,records=records,
                           timing=before,clients={s:c.latest for s,c in clients.items()})
                with checkpoint.open("xb") as f:t.save(state,f)
                save(path/"handoff.json",dict(source=source,sha=digest(checkpoint),pid=os.getpid(),
                     retained=sorted(clients),seconds=time.monotonic()-start))
                return
        if hasattr(sim,"verify"):sim.verify()
        else:sim.verify_slots()
    check(not clients and len(records)==12 and len(pool.history)==3*scale,"coverage")
    save(root/"results"/(label+".json"),dict(source=source,policy=mode,layout=layout,first=first,scale=scale,
         registered=pool.done,history=pool.history,records=records,timing=before,solver=details,physics=counts,
         elapsed_s=time.monotonic()-start,pid=os.getpid(),
         previous=load(path/"handoff.json") if stage is not None else None,
         scope="Real PPO, diagnostic trace-copy costs included. No qualification claim."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"worker")
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],sys.argv[7])
