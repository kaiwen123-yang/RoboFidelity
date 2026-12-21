"""Discrete, causal, per-learner allocation. One unit buys 128 world-actions.
Only the signed per-world score and previous observations of the same learner enter.
"""
from itertools import product
from math import isfinite

# (window, value of a fractional saving, maximum fractional predicted loss).
POLICIES={"L_pair":(2,1.,.08),"L_window":(4,1.,.08),"L_fast":(4,2.,.20),
          "L_net":(4,0.,0.),"L_rank":(1,0.,0.)}
WIDTHS=tuple(range(0,4097,128))


def table(grids):
    out={}
    for grid in grids:
        assert grid["kernel"]=="mvjt"
        for k,v in grid["table"].items():
            k=int(k)
            assert k not in out and isfinite(v["ms"]) and v["ms"]>0
            assert v["route"] in (("direct",) if k in (0,4096) else ("two","pack","dual"))
            out[k]=v
    assert tuple(sorted(out))==WIDTHS
    return out


def relative_cost(frozen):
    # Average two *fixed* scenarios: identical budget at all learners, or seven
    # other learners at the original 128. Never read live neighbours' scores.
    def ms(k):
        value=frozen[k]["paired_ms"]
        assert value>0 and isfinite(value)
        return value
    return [(.5*ms(1024*i)+.5*ms(896+128*i))/ms(1024) for i in range(5)]


def verified(grids,meter):
    values=table(grids)
    for k,r in values.items():
        row=meter["table"][str(k)]
        assert all(row[f]==v for f,v in r.items())
        if "paired_ms" in row:r["paired_ms"]=row["paired_ms"]
    assert len(meter["panels"])==18 and len(meter["switches"])==66
    assert all(row["delta"]=={"auto":{},"dual":{}} for row in meter["switches"])
    relative_cost(values)
    return values


def legal(window,left):
    # At most 4 actions. Enforce exact repayment at the end of each window.
    assert window in (1,2,4) and 1<=left<=window
    return [v for v in product(range(window+1),repeat=left) if sum(v)<=window]


class Allocator:
    def __init__(self,arm,frozen,device,torch):
        self.t=torch
        self.window,self.weight,self.limit=POLICIES[arm]
        self.cost=relative_cost(frozen)
        self.history=None
        self.data={}
        for left in range(1,self.window+1):
            opts=legal(self.window,left)
            v=torch.tensor(opts,device=device,dtype=torch.long)
            fees=torch.tensor([sum(self.cost[i] for i in h)/left for h in opts],device=device)
            self.data[left]=(v[:,0],v[:,1:],v.sum(1),fees)
        self.ranks=torch.arange(512,device=device).view(1,-1)

    def choose(self,scores,tick,selected):
        t=self.t
        assert scores.ndim==2 and scores.shape[1]==512 and selected.shape==scores.shape
        t._assert_async(t.isfinite(scores).all(),"nonfinite net effect")
        ordered,ids=t.sort(scores,dim=1,descending=True,stable=True)
        left=self.window-tick%self.window
        if left==self.window:
            self.balance=t.full_like(ids[:,0],self.window)
        # Explicit small reduction. Never use nondeterministic floating prefix scans.
        parts=ordered.reshape(-1,4,128).sum(-1)
        prefix=[t.zeros_like(parts[:,0])]
        for i in range(4):prefix.append(prefix[-1]+parts[:,i])
        now=t.stack(prefix,1)
        if self.history is None:self.history=now
        first,future,total,fees=self.data[left]
        valid=total[None,:]==self.balance[:,None]
        gain=now.index_select(1,first)
        for i in range(left-1):gain=gain+self.history.index_select(1,future[:,i])
        gain=gain.masked_fill(~valid,-t.inf)
        best,blind=gain.max(1,keepdim=True)
        scale=best.abs().clamp_min(1.e-12)
        safe=gain>=best-self.limit*scale
        objective=((gain-best)/scale-self.weight*fees[None,:]).masked_fill(~safe,-t.inf)
        ix=objective.argmax(1)
        take=first[ix]
        t._assert_async((valid.gather(1,ix[:,None]) & safe.gather(1,ix[:,None])).all(),"unfunded")
        selected.scatter_(1,ids,self.ranks<take[:,None]*128)
        self.balance=self.balance-take
        if left==1:t._assert_async((self.balance==0).all(),"unspent quota")
        self.history=.75*self.history+.25*now
        loss=(best-gain.gather(1,ix[:,None]))/scale
        return t.stack([take.float(),first[blind.flatten()].float(),loss.flatten(),fees[ix],
                        (scores*selected).sum(1)],1)
