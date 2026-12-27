"""Execute the exact command-prefix plan. Logical controller rows remain separate throughout."""
from __future__ import annotations

from unittest.mock import patch
from robofidelity.prefix27 import N,T,PANELS,plan,verify


def equal_bits(x,y):
    import torch as t
    return x.shape==y.shape and x.dtype==y.dtype and t.equal(
        x.contiguous().view(t.uint8), y.contiguous().view(t.uint8))


def make_segment(n,cfg):
    """Ten physical readouts per action. Persist full logical records in one separate buffer."""
    from p03 import cmd_common,cmd_bandwidth

    class ShortMonitor(cmd_bandwidth.Recorder):
        def __init__(self,plant):
            import torch as t
            with patch.object(cmd_bandwidth,"N",n),patch.object(cmd_bandwidth,"STEPS",1):
                super().__init__(plant)
            self.torque=self.wp.to_torch(plant.data.actuator_force)
            verify(self.torque.shape==(n,12),"torque layout")
            self.sample["torque"]=t.empty_like(self.sample["ctrl"])

        def capture_launch(self,graph):
            super().capture_launch(graph)
            self.sample["torque"][self.count-1].copy_(self.torque)

    sim=cmd_common.Plant(n,cfg)
    sim.wp=ShortMonitor(sim)
    sim.warm=sim.wp.to_torch(sim.data.qacc_warmstart)
    sim.time=sim.wp.to_torch(sim.data.time)
    sim.acc=sim.wp.to_torch(sim.data.qacc)
    return sim


def carry(plant):
    return {k:getattr(plant,k) for k in ("q","v","u","wrench","warm","time","acc","warning")}


def fork_state(source,dest,indices):
    """Persist the complete Go2 integrator inputs. This contract is specific to the fixed 4.0.0 model."""
    a,b=carry(source),carry(dest)
    for name,y in b.items():
        x=a[name].index_select(0,indices)
        verify(x.shape==y.shape and x.dtype==y.dtype,"fork shape "+name)
        y.copy_(x)
        verify(equal_bits(x,y),"fork transfer "+name)


class Forked:
    def __init__(self,mode,policies,cfg,maker=make_segment,record=True):
        import torch as t
        verify(mode in ("head","group"),"need a fork schedule")
        self.n=policies*len(PANELS)*N
        self.started=False
        self.ticks=self.window=self.physical=0
        self.plan=plan(mode,policies)
        self.plants=[maker(len(x.pick),cfg) for x in self.plan]
        p=self.plants[0]
        self.pick=[t.tensor(x.pick,dtype=t.long,device=p.q.device) for x in self.plan]
        self.expand=[t.tensor(x.expand,dtype=t.long,device=p.q.device) for x in self.plan]
        self.q,self.v,self.u=(a.index_select(0,self.expand[0]) for a in (p.q,p.v,p.u))
        self.wp=p.wp
        for key in ("initial","neutral","lo","hi"):
            setattr(self,key,getattr(p,key))
        self.record=record
        if record:
            self.samples={k:v.new_empty((T*10,self.n,*v.shape[2:])) for k,v in self.inputs(p).items()}
        self.switches=[]

    @staticmethod
    def inputs(p):
        return dict(p.wp.sample,warning=p.wp.warn)

    def collapse(self,value):
        x=value.index_select(0,self.pick[self.window])
        verify(equal_bits(value,x.index_select(0,self.expand[self.window])),
               f"unequal shared inputs at decision {self.ticks}, window {self.window}")
        return x

    def reset(self,mask):
        p=self.plants[self.window]
        p.reset(self.collapse(mask))
        self.q.copy_(p.q.index_select(0,self.expand[self.window]))
        self.v.copy_(p.v.index_select(0,self.expand[self.window]))

    def step(self,action,bias,down):
        import torch as t
        verify(self.ticks<T,"overshoot")
        if not self.started:
            # run_panel sets yaw and lateral velocity directly *after* the initial reset.
            self.plants[0].q.copy_(self.collapse(self.q))
            self.plants[0].v.copy_(self.collapse(self.v))
            self.started=True
        if self.ticks==self.plan[self.window].end:
            i=self.window
            parent=self.expand[i].index_select(0,self.pick[i+1])
            fork_state(self.plants[i],self.plants[i+1],parent)
            self.switches.append(self.ticks)
            self.window+=1
        p=self.plants[self.window]
        fan=self.expand[self.window]
        verify(self.plan[self.window].start<=self.ticks<self.plan[self.window].end,"window")
        p.wp.count=0
        results=p.step(self.collapse(action),self.collapse(bias),self.collapse(down))
        verify(p.wp.count==10,"all feedback instants")
        for dst,src in ((self.q,p.q),(self.v,p.v),(self.u,p.u)):
            t.index_select(src,0,fan,out=dst)
        if self.record:
            lo=self.ticks*10
            for k,v in self.inputs(p).items():
                t.index_select(v,1,fan,out=self.samples[k][lo:lo+10])
        self.ticks+=1
        self.physical+=len(self.plan[self.window].pick)
        return tuple(z.index_select(0,fan) for z in results)


def rollout(mode,detail,cfg,trials,matrix):
    """The legacy E12 runner, individual 384-wide networks, 500 Hz sensors and frozen inputs."""
    import torch as t
    from p03 import cmd_common,cmd_eval
    from p04.e12_train import channels
    from tools import rf_long_eval as ev

    count=len(trials)//len(PANELS)
    verify(count==24 and len(trials)==72,"evaluation width")
    for i,(meta,_) in enumerate(trials):
        base=trials[i%count][0]
        verify(meta["panel"]==PANELS[i//count] and
               all(meta[k]==base[k] for k in ("actor","checkpoint","update","seed")),"panel actor")
    sim=Forked(mode,count,cfg)
    networks=[]
    for meta,state in trials:
        actor=cmd_common.net(12)
        actor.load_state_dict(state,strict=True)
        networks.append(actor.eval())

    def predict(x):
        return t.cat([model(chunk) for model,chunk in zip(networks,x.split(N),strict=True)])

    previous=sim.v[:,3:6].clone()
    seen=t.empty(T,sim.n,15,device="cuda")
    requests=t.empty(T,sim.n,12,device="cuda")
    ticks=0
    old_reset,old_step=sim.reset,sim.step

    def reset(mask):
        old_reset(mask)
        previous[mask]=sim.v[mask,3:6]

    def step(action,bias,down):
        requests[ticks-1].copy_(action)
        return old_step(action,bias,down)

    def observe(qj,vj,current,err,last,cmd,phase,unused):
        nonlocal ticks
        gyro,feedback=channels("keep_avg",current,previous,last)
        x=cmd_common.observation(qj,vj,gyro,err,feedback,cmd,phase,"track")
        previous.copy_(current)
        seen[ticks,:,:3].copy_(x[:,24:27])
        seen[ticks,:,3:].copy_(x[:,28:40])
        ticks+=1
        return x

    sim.reset,sim.step=reset,step
    panel=ev.runner(cmd_eval,ev.tiled(matrix,len(trials)),observe)
    records,elapsed=panel(sim,predict,"track","commands",None)
    verify(ticks==sim.ticks==T and sim.switches==[w.start for w in sim.plan[1:]],"recording")
    verify(sim.physical==sum(w.work for w in sim.plan),"physical action count")
    limits=[v.cpu().numpy() for v in (sim.neutral,sim.lo,sim.hi)]
    sim.wp.synchronize()
    detail.update(world_actions=sim.physical,splits=sim.switches,widths=[len(x.pick) for x in sim.plan])
    return records,sim.samples,requests,seen,limits,elapsed
