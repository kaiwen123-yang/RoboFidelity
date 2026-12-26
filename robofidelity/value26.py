"""A policy-private pre-solve rule and signed actor-gradient projection for matched PPO forks."""
from __future__ import annotations

NAMES=("motion","speed","spin","joint_speed","height","tilt","impact","margin","support",
       "change","ready","stand","hold","age","left","noise","effort","work","gap","reach")
MODES=("random","event","physical","magnitude","signed")
WORLDS, QUOTA = 512,128


def fields(q,v,ctrl,hist,last,held,cmd,clock,age,j,z):
    """All entries are observable before the next physics solve. z is this policy's own action noise."""
    import torch as t
    from p03.e11_signal import TH
    up=1-2*q[:,4:6].square().sum(1)
    load=hist[-1].clamp(0,450)
    stop=cmd[:,0]==0
    pair=t.minimum(hist[:,:,[0,1]],hist[:,:,[3,2]]).amin(0)
    ready=(pair>=TH) & (last[:,None]==last.new_tensor([-1,1]))
    moving=~stop
    event=ready.any(1)&moving
    stand=stop & (held>=91)
    features=t.stack([moving.float(),v[:,0:2].norm(dim=1),v[:,3:6].norm(dim=1),
        v[:,6:].abs().amax(1),q[:,2],1-up,load.amax(1),
        t.exp(-(load-TH).abs()/12).amax(1),(load>=TH).float().mean(1),
        (load-hist[0].clamp(0,450)).abs().amax(1),event.float(),stand.float(),held.float()/101,
        t.full_like(up,age/512.),t.full_like(up,(32-j)/32.),z.norm(dim=1),
        (q[:,7:]-ctrl).abs().amax(1),((q[:,7:]-ctrl)*v[:,6:]).abs().sum(1),
        (cmd[:,0]-v[:,0]).abs(),(clock.float()/600.)],dim=1)
    return features


def expand(x):
    """Low-order interactions among contact history, motion, training age and action context."""
    import torch as t
    return t.cat([x,x*x,x[:,13:14]*x[:,:13],x[:,14:15]*x[:,:13],x[:,10:11]*x[:,15:]],1)


def rank(x, mode, fit=None):
    import torch as t
    if mode=="physical":
        return x[:,2]+x[:,3]+.01*x[:,9]+10*x[:,5]
    if mode=="event":
        return 2*(x[:,10]+x[:,11])+x[:,7]+.001*x[:,9]
    if mode in ("magnitude","signed"):
        norm=((x.double()-fit["mean"])/fit["sd"]).clamp(-6,6)
        return expand(norm)@fit[mode]
    raise ValueError(mode)


def select(scores,quota=QUOTA):
    """Rows are permanent policy IDs. Ties break by local world ID."""
    import torch as t
    if scores.ndim!=2 or not 0<quota<scores.shape[1]:
        raise ValueError("private matrix and quota")
    ids=t.argsort(scores,dim=1,descending=True,stable=True)[:,:quota]
    return t.zeros_like(scores,dtype=t.bool).scatter_(1,ids,True)


def projected(net, high, low):
    """Directional derivative of the initial on-policy surrogate, with branch advantages fixed.

    Returns one signed contribution per sample. Its mean is ||g_low - g_high||² up to rounding.
    Neither the normalization dependence nor Adam and later PPO steps are linearized away in validation.
    """
    import torch as t
    params=dict(net.actor.named_parameters())
    std=net.logstd.detach().exp()
    def partial(weights, b):
        mu=t.func.functional_call(net.actor,weights,(b["x"],))
        return .5*((b["a"]-mu)/std).square().sum(1)*b["adv"]
    def gaps(weights):
        return partial(weights,low)-partial(weights,high)
    deriv=t.autograd.grad(gaps(params).mean(),tuple(params.values()))
    direction={k:v.detach() for k,v in zip(params,deriv,strict=True)}
    norm=sum(v.double().square().sum() for v in deriv)
    with t.no_grad():
        _,p=t.func.jvp(gaps,(params,),(direction,))
        ratio=float(norm)
        if not (t.isfinite(p).all() and abs(float(p.double().mean())-ratio)<=1e-8+ratio*1e-4):
            raise ValueError("actor projection inconsistent")
        return p.double(),ratio
