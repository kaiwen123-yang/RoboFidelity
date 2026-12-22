"""V3 pass through a stable live cohort with actual state slices and batched audit.
The learner, sampler, optimizer, reward and postprocess are those from rf_blend_pool.
"""
from pathlib import Path
import os
import sys
import time
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/"scripts"),str(ROOT/"tools")]
from tools import rf_blend_pool as old,rf_resident_exec as lanes
from tools.rf_speed_trace import wp,t,init,fit,gpu,check,save,load,digest
from robofidelity import deep21,roster21,resident22

W=old.W


class AuditSlab:
    """One device-to-host transfer per tensor field per update, same byte digest per client."""
    def __init__(self):
        self.storage=None
        self.calls=0
        self.transfers=0

    def add(self,*xs):
        if self.storage is None:
            self.storage=[v.new_empty((32,*v.shape)) for v in xs]
        check(self.calls<32 and len(xs)==9,"audit length")
        for dst,v in zip(self.storage,xs,strict=True):dst[self.calls].copy_(v)
        self.calls+=1

    def flush(self,clients):
        check(self.calls==32,"incomplete update")
        snapshot=[x.cpu() for x in self.storage]
        self.transfers+=len(snapshot)
        for i,c in enumerate(clients):
            sl=slice(i*W,(i+1)*W)
            check(not c.frames,"audit consumer")
            for j in range(32):
                c.frames.append(tuple(v[j,:,sl] if k in (1,2) else v[j,sl] for k,v in enumerate(snapshot)))
        self.calls=0


class Resident(old.Client):
    def __init__(self,desc,sim,cfg,folder,source,snapshot,seat):
        self.seed=desc.seed
        self.quota=desc.quota
        self.arm="budget"+str(self.quota)
        self.cohort=8
        self.target=desc.rounds
        self.saved=snapshot
        self.resume=snapshot is not None
        self.local=0
        self.frames=[]
        self.path=folder/str(self.seed)
        self.path.mkdir(exist_ok=self.resume)
        self.rng=t.Generator(device="cuda").manual_seed(7128222+self.seed)
        self.seat=seat
        sl=slice(seat*W,(seat+1)*W)
        self.buf={k:wp.to_torch(getattr(sim.data,k))[sl] for k in old.CARRY}
        for v in self.buf.values():v.zero_()
        self.buf["qpos"].copy_(sim.q0)
        self.buf["qvel"].copy_(sim.v0)
        self.trace=SimpleNamespace(tr=sim.wp.tr[:,sl],xy=sim.wp.xy[:,sl])
        self.trace.tr.zero_()
        self.trace.xy.zero_()
        self.view=SimpleNamespace(q=self.buf["qpos"],v=self.buf["qvel"],u=self.buf["ctrl"],wp=self.trace,
                                  neutral=sim.neutral,q0=sim.q0,v0=sim.v0,scale=sim.scale)
        self.report=old.vm.Report(True,True,False)
        make,self.lane_hash=old.build(self.report,self)
        self.lane=make(self.path,source,"coupled",self.seed,self.view,cfg,dict(source=source),
                       self.target,False,source)
        self.proposal=next(self.lane)

    def end(self,ctx):
        super().end(ctx)
        # The lane mutates the same running totals dict at the next barrier.
        # Store the values that correspond to this update's saved fingerprint.
        fields=self.record["fields"]
        fields["totals"]=dict(fields["totals"])
        check(old.fingerprint(fields["totals"])==self.record["state"]["totals"],"running totals")


def block(sim,clients,slab):
    check([c.seat for c in clients]==list(range(8)) and sim.n==8*W,"layout")
    slices=[slice(i*W,(i+1)*W) for i in range(8)]
    for c in clients:
        if c.proposal is None:c.proposal=next(c.lane)
    quotas=tuple(c.quota for c in clients)
    expected=t.tensor(quotas,device=sim.q.device)
    k=sum(quotas)
    if hasattr(sim,"bind_quotas"):sim.bind_quotas(quotas)
    else:sim.known=k
    for j in range(32):
        with t.no_grad():
            args=[t.cat(z) for z in zip(*(c.proposal for c in clients),strict=True)]
            mask=t.stack([c.choose() for c in clients])
            t._assert_async((mask.sum(1)==expected).all(),"private quota")
            up,fall,bad,invalid,warn=sim.execute(*args,mask.flatten())
            slab.add(mask.flatten(),sim.wp.tr,sim.wp.xy,sim.q,sim.v,sim.u,warn,fall,bad)
        reset=[c.lane.send((up[sl],fall[sl],bad[sl],warn[sl],(c.local*32+j+1)*10))
               for c,sl in zip(clients,slices,strict=True)]
        with t.no_grad():
            failed,*flags=t.stack([invalid.any(),*[m.any() for m in reset]]).tolist()
            check(not failed,"invalid physics")
            if any(flags):
                joint=t.cat(reset)
                q,v=sim.q.clone(),sim.v.clone()
                sim.reset(joint)
                check(bool((((sim.q==q).all(1)&(sim.v==v).all(1))|joint).all()),"neighbor reset")
            if j==31:slab.flush(clients)
        for c,flag in zip(clients,flags,strict=True):c.proposal=c.lane.send(flag)
    check(all(c.proposal is None for c in clients),"PPO barrier")
    for c in clients:
        if c.local==c.target:
            try:next(c.lane)
            except StopIteration as done:
                check(done.value["training_complete"] and done.value["seed"]==c.seed,"end")
            else:raise ValueError("missing receipt")
    return k


def compact(state):
    # Views of physical slots must never persist a whole cohort's backing storage.
    if isinstance(state,t.Tensor):return state.detach().to("cpu",copy=True).contiguous()
    if isinstance(state,dict):return {k:compact(v) for k,v in state.items()}
    if isinstance(state,list):return [compact(v) for v in state]
    if isinstance(state,tuple):return tuple(compact(v) for v in state)
    return state


def run(root,label,mode,first,scale,part,layout):
    check(part in ("full","pause","restore") and layout in ("native","lanes"),"protocol")
    source=digest(__file__)
    start=time.monotonic()
    base,cfg=init()
    path=root/"pool"/label
    path.mkdir(parents=True,exist_ok=part=="restore")
    pool=roster21.Pool(roster21.requests(first,scale,mode!="fifo"),policy=mode)
    clients={}
    staged={}
    records={}
    slots=[]
    timing=[]
    statefile=path/"handoff.pt"
    config=[mode,first,scale,layout,source,digest(old.__file__),digest(root/"lib/pack.so")]
    if part=="restore":
        data=load(path/"handoff.json")
        check(data["sha"]==digest(statefile) and data["pid"]!=os.getpid(),"process boundary")
        snapshot=t.load(statefile,weights_only=True,map_location="cpu")
        check(snapshot["args"]==config,"snapshot")
        pool.restore(snapshot["history"])
        staged=snapshot["clients"]
        slots=snapshot["slots"]
        timing=snapshot["timing"]
        records=snapshot["records"]
    slab=AuditSlab()
    with fit.physics(gpu,base,"fixed") as hooks,deep21.install("roundjt") as detail:
        driver=old.native.implementation if layout=="native" else lanes.implementation
        sim=driver(root,"native")(4096,cfg,"split")
        while not pool.complete():
            batch=pool.admit()
            physical=resident22.place(slots[-1] if slots else [],batch)
            tic=time.monotonic()
            # Preserve a partially serviced client if another one takes its slot.
            for s in set(clients)-set(physical):
                staged[s]=compact(clients[s].latest)
                clients.pop(s).lane.close()
            for seat,s in enumerate(physical):
                if s not in clients:
                    payload=staged.pop(s,None)
                    check(bool(pool.done[s])==(payload is not None),"unaccounted reentry")
                    if payload is not None:
                        for key,value in payload.items():
                            check(old.fingerprint(value)==records[str(s)][-1]["state"][key],"restored "+key)
                    clients[s]=Resident(pool.tasks[s],sim,cfg,path,source,payload,seat)
            k=block(sim,[clients[s] for s in physical],slab)
            pool.commit(batch)
            slots.append(physical)
            for s in physical:
                c=clients[s]
                check(c.local==pool.done[s],"clock")
                records.setdefault(str(s),[]).append(c.record)
                if c.local==c.target:clients.pop(s).lane.close()
            timing.append(dict(high=k,wall_s=time.monotonic()-tic))
            print("completed",label,len(slots),k,flush=True)
            if part=="pause" and len(slots)==scale:
                frozen={s:compact(c.latest) for s,c in clients.items()}
                with statefile.open("xb") as f:
                    t.save(dict(args=config,history=pool.history,slots=slots,records=records,
                                timing=timing,clients={**staged,**frozen}),f)
                save(path/"handoff.json",dict(sha=digest(statefile),pid=os.getpid(),
                     seconds=time.monotonic()-start,retained=sorted({*staged,*frozen})))
                return
        sim.verify()
    check(not clients and not staged and len(records)==12,"complete roster")
    save(root/"results"/(label+".json"),dict(source=source,first=first,scale=scale,policy=mode,
          layout=layout,registered=pool.done,history=pool.history,slots=slots,records=records,
          timing=timing,physics=hooks,solver=detail,pid=os.getpid(),elapsed_s=time.monotonic()-start,
          previous=load(path/"handoff.json") if part=="restore" else None,
          frame_readbacks=9*len(slots),scope="Same V3 audit at update barriers. Setup included, no E12."))


if __name__=="__main__":
    check(__debug__ and os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS"),"dedicated diagnostic")
    run(Path(sys.argv[1]),sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),sys.argv[6],sys.argv[7])
