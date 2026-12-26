"""Fixed-eight PPO graph replay. Inputs and orders change, addresses and arithmetic shapes do not."""
from __future__ import annotations

import inspect
import textwrap
from types import SimpleNamespace, MethodType

from tools.rf_pool import check


def functions():
    """Use the exact registered minibatch expressions, including all losses, gradients and moments."""
    from tools import rf_wide as wide
    namespace=dict(vars(wide))
    source=textwrap.dedent(inspect.getsource(wide.Pool.learn))
    start="            obs = x[row, ids]"
    finish="    return policy.detach(), critic.detach(), norm"
    check(source.count(start)==source.count(finish)==1,"PPO source drift")
    prep=source[:source.index("    for e in range(EPOCHS):")]
    prep+="    return (x,raw,lp,value,adv,label,done,act,row),orders\n"
    body=textwrap.dedent(source[source.index(start):source.index(finish)])
    step=("def step(self, inputs, ids):\n"
          "    x,raw,lp,value,adv,label,done,act,row=inputs\n"
          "    b,w=self.bank,self.w\n"+textwrap.indent(body,"    ")+finish+"\n")
    adam=textwrap.dedent(inspect.getsource(wide.Bank.adam))
    guard='check(bool(t.isfinite(norm).all()), "non-finite gradient")'
    check(adam.count(guard)==1,"Adam source drift")
    # Device flag is sticky across all 32 steps. Nothing is published before checking it.
    adam=adam.replace(guard,"self.nonfinite.logical_or_(~t.isfinite(norm).all())")
    exec(compile(prep+"\n"+step+"\n"+adam,"<rf-graph26>","exec"),namespace)
    return namespace["learn"],namespace["step"],namespace["adam"]


class Replay:
    """A private replay for one tile. The generator list is refreshed after a replacement."""
    def __init__(self,pool,sl,bank,parts,use_graph):
        import torch as t
        self.pool,self.sl,self.bank=pool,sl,bank
        self.prepare,self.step,adam=parts
        self.use_graph=use_graph
        self.device=pool.device
        self.w,self.s,self.sim,self.a=pool.w,8,pool.sim,pool.a
        self.bank.nonfinite=t.zeros((),device=self.device,dtype=t.bool)
        self.bank.adam=MethodType(adam,self.bank)
        self.graph=None
        self.calls=0
        self.stream=t.cuda.Stream() if use_graph else None

    def __call__(self,batch):
        import torch as t
        from tools.rf_wide import ROLL, BATCHES, EPOCHS
        self.gen=self.pool.gen[self.sl]
        inputs,orders=self.prepare(self,[x[self.sl] for x in batch])
        self.bank.nonfinite.zero_()
        if self.use_graph:
            if self.graph is None:
                self.inputs=[x.clone() for x in inputs]
            else:
                for dest,src in zip(self.inputs,inputs,strict=True):
                    check(dest.shape==src.shape and dest.dtype==src.dtype,"graph input")
                    dest.copy_(src)
        for e in range(EPOCHS):
            for ids in orders[:,e].split(ROLL*self.w//BATCHES,1):
                if not self.use_graph:
                    result=self.step(self,inputs,ids)
                else:
                    if self.calls==0:
                        # Keep original strides even for a view into a larger per-epoch permutation.
                        self.ids=t.empty_strided(ids.shape,ids.stride(),device=ids.device,dtype=ids.dtype)
                    self.ids.copy_(ids)
                    if self.calls<2:
                        self.stream.wait_stream(t.cuda.current_stream())
                        with t.cuda.stream(self.stream):
                            result=self.step(self,self.inputs,self.ids)
                        t.cuda.current_stream().wait_stream(self.stream)
                    else:
                        if self.graph is None:
                            t.cuda.synchronize()
                            self.graph=t.cuda.CUDAGraph()
                            with t.cuda.graph(self.graph,stream=self.stream):
                                self.saved=self.step(self,self.inputs,self.ids)
                        self.graph.replay()
                        result=self.saved
                self.calls+=1
        check(not self.bank.nonfinite.item(),"nonfinite PPO graph, discard entire update")
        return result


def tiles(pool):
    from tools import rf_wide as wide
    check(pool.s%8==0,"fixed tile")
    out=[]
    for lo in range(0,pool.s,8):
        sl=slice(lo,lo+8)
        b=object.__new__(wide.Bank)
        b.__dict__.update(vars(pool.bank))
        b.s=8
        b.p=[p[sl].detach().requires_grad_() for p in pool.bank.p]
        b.m,b.v=([p[sl] for p in seq] for seq in (pool.bank.m,pool.bank.v))
        b.step=pool.bank.step[sl]
        out.append((sl,b))
    return out


def install(pool,use_graph=True):
    import torch as t
    check(not hasattr(pool,"replays"),"already installed")
    chunks=tiles(pool)
    parts=functions()
    pool.replays=[Replay(pool,sl,bank,parts,use_graph) for sl,bank in chunks]
    def forward(name,x,depth=None):
        return t.cat([b.run(name,x[sl],depth) for sl,b in chunks])
    def learn(batch):
        return tuple(t.cat(v) for v in zip(*(r(batch) for r in pool.replays),strict=True))
    pool.bank.run=forward
    pool.learn=learn


def take(pool,slot):
    """Save private state after an optimizer barrier. No references to other learners."""
    import torch as t
    check(pool.prior is not None and pool.boot_obs is not None,"need a completed update")
    sl=slice(slot*pool.w,(slot+1)*pool.w)
    def freeze(x):
        return x.detach().cpu().clone()
    return dict(seed=pool.slot[slot]["seed"],w=pool.w,dt=pool.a.dt,
        p=[freeze(x[slot]) for x in pool.bank.p],m=[freeze(x[slot]) for x in pool.bank.m],
        v=[freeze(x[slot]) for x in pool.bank.v],step=freeze(pool.bank.step[slot]),
        seed_world=freeze(pool.seed[sl]),index=freeze(pool.index[sl]),
        task={k:freeze(getattr(pool,k)[sl]) for k in pool.STATE},rng=freeze(pool.gen[slot].get_state()),
        hist=freeze(pool.hist.hist[:,sl]),last=freeze(pool.hist.last[sl]),held=freeze(pool.shape.held[sl]),
        phys={k:freeze(x[sl]) for k,x in pool.sim.carry().items()},
        feedback={k:freeze(getattr(pool.sim,k)[:,sl]) for k in ("trace","xy","pos")},
        boot=freeze(pool.boot_obs[sl]),prior=freeze(pool.prior[sl]),
        count=int(pool.bank.step[slot].item())//32)


def restore(pool,slot,state):
    import torch as t
    i=slot
    sl=slice(i*pool.w,(i+1)*pool.w)
    check(pool.w==state["w"] and pool.a.dt==state["dt"] and pool.slot[i]["seed"]==state["seed"],
          "incorrect destination")
    check(int(state["step"])==32*state["count"] and bool((state["seed_world"]==state["seed"]).all()),
          "private clock")
    with t.no_grad():
        for k in ("p","m","v"):
            for x,y in zip(getattr(pool.bank,k),state[k],strict=True):
                x[i].copy_(y)
        pool.bank.step[i].copy_(state["step"])
        pool.seed[sl].copy_(state["seed_world"])
        check(t.equal(pool.index[sl].cpu(),state["index"]),"world ID")
        for k,v in state["task"].items():
            getattr(pool,k)[sl].copy_(v)
        pool.gen[i].set_state(state["rng"])
        pool.hist.hist[:,sl].copy_(state["hist"])
        pool.hist.last[sl].copy_(state["last"])
        pool.shape.held[sl].copy_(state["held"])
        for k,x in pool.sim.carry().items():
            x[sl].copy_(state["phys"][k])
        for k,x in state["feedback"].items():
            getattr(pool.sim,k)[:,sl].copy_(x)
        if pool.boot_obs is None:
            pool.boot_obs=t.zeros((pool.n,state["boot"].shape[1]),device=pool.device)
            pool.prior=t.ones(pool.n,dtype=t.bool,device=pool.device)
        pool.boot_obs[sl].copy_(state["boot"])
        pool.prior[sl].copy_(state["prior"])
        pool.slot[slot]["update"]=state["count"]
