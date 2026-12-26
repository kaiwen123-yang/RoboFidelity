"""Pre-solve foot geometry and per-action TD sensitivity. No future rollout features."""
from __future__ import annotations
import math
from robofidelity import value26 as old

EXTRA=("clearance","inbound","crossing","motion_gap","loaded","quiet","first_touch","vertical",
       "support_loss","cross_speed","horizontal","switch","stopping","threshold","unstable","impact_energy")


class Features:
    """Forward kinematics from the exact 12 joint-angle and root convention used by the Go2 solver."""
    def __init__(self,m,device="cpu"):
        import numpy as np
        import torch as t
        from robofidelity.go2_fast import constants
        constants(m)
        legs=("FL","FR","RL","RR")
        body=[m.body(f"{side}_{link}").id for side in legs for link in ("hip","thigh","calf")]
        self.ids=[m.geom(k).id for k in legs]
        foot=[m.body(k+"_foot").id for k in legs]
        self.device=device
        make=lambda a:t.as_tensor(np.array(a,copy=True),device=device,dtype=t.float32)
        self.axes=make(m.jnt_axis[1:]).reshape(4,3,3)
        self.offsets=make(m.body_pos[body]).reshape(4,3,3)
        self.foot=make(m.body_pos[foot]+m.geom_pos[self.ids])
        self.height=make(m.geom_size[self.ids,0]+m.geom_pos[m.geom("floor").id,2])
        self.I=t.eye(3,device=device)
        x,y,z=self.axes.unbind(-1)
        o=t.zeros_like(x)
        self.K=t.stack((o,-z,y,z,o,-x,-y,x,o),-1).view(4,3,3,3)
        self.K2=self.K@self.K

    def motion(self,q,v):
        import torch as t
        w,x,y,z=q[:,3:7].unbind(1)
        rot=t.stack([1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y),
                     2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x),
                     2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)],1).view(-1,1,3,3)
        apply=lambda a,b:(a@b.unsqueeze(-1)).squeeze(-1)
        pos,vel=q[:,None,:3],v[:,None,:3]
        omega=apply(rot,v[:,None,3:6])
        theta=q[:,7:].reshape(-1,4,3,1,1)
        speed=v[:,6:].reshape(-1,4,3,1)
        local=self.I+theta.sin()*self.K+(1-theta.cos())*self.K2
        for j in range(3):
            r=apply(rot,self.offsets[:,j])
            pos=pos+r
            vel=vel+t.linalg.cross(omega.expand_as(r),r)
            omega=omega+apply(rot,self.axes[:,j])*speed[:,:,j]
            rot=rot@local[:,:,j]
        r=apply(rot,self.foot)
        return pos+r,vel+t.linalg.cross(omega,r)

    def __call__(self,env,j,cmd,noise,action,age):
        import torch as t
        from p03.e11_signal import TH
        p,v=self.motion(env.q,env.v)
        gap=p[:,:,2]-self.height
        vz=v[:,:,2]
        horiz=v[:,:,:2].norm(dim=2)
        before=env.hist.hist[-1]
        closing=(-vz).clamp_min(0.)
        near=t.exp(-gap.abs()/.01)
        end=gap+.02*vz
        approach=t.exp(-end.abs()/.01)
        impact=(gap>0)&(end<=0)
        lift=(gap<=0)&(end>0)
        stop=(cmd[:,0]==0).float()
        mx=lambda a:a.amax(1)
        extra=t.stack((gap.amin(1),mx(closing),impact.float().sum(1),mx(approach),
                       mx(near*before.clamp(0,450)),(before<1).float().mean(1),
                       mx(impact*closing),mx(vz.abs()*near),mx(vz.clamp_min(0.)*(before>=TH)),
                       mx(lift*horiz),mx(near*horiz),lift.float().sum(1),stop*env.v[:,:2].norm(dim=1),
                       stop*t.exp(-(env.v[:,:2].norm(dim=1)-.05).abs()/.03),
                       env.v[:,3:5].square().sum(1),mx((impact.float()+near)*closing.square())),1)
        basic=old.fields(env.q,env.v,action,env.hist.hist,env.hist.last,env.shape.held,cmd,
                         env.clock,age,j,noise)
        return t.cat((basic,extra),1)


def design(x):
    import torch as t
    return t.cat((x,x*x,x[:,10:11]*x,x[:,11:12]*x,x[:,14:15]*x,x[:,16:17]*x[:,20:]),1)


def train(x,y):
    import torch as t
    x=x.double()
    mu=x.mean(0)
    sd=x.std(0).clamp_min(1e-6)
    z=design(((x-mu)/sd).clamp(-6,6))
    z=z-z.mean(0)
    y=y.double()
    n=len(y)
    w=t.linalg.solve(z.T@z/n+.03*t.eye(z.shape[1],dtype=z.dtype),z.T@(y-y.mean(0))/n)
    if not bool(t.isfinite(w).all()):
        raise ValueError("bad fit")
    return dict(mean=mu.tolist(),sd=sd.tolist(),coef=w.T.tolist())


def scores(x,mode,model):
    if mode in ("physical","event"):
        return old.rank(x,mode)
    if mode=="gap":
        return 2*x[:,22]+x[:,23]+x[:,26]+x[:,28]+.25*x[:,30]+x[:,33]
    j=("td","actor").index(mode)
    z=((x.double()-model["mean"])/model["sd"]).clamp(-6,6)
    return design(z)@model["coef"][j]


def labels(net,fine,cheap):
    """One exact paired action from a common parent, with separate event and bootstrap contributions."""
    import torch as t
    with t.no_grad():
        dx=fine[4]-cheap[4]
        dv=.99*(fine[7]*(~fine[5])-cheap[7]*(~cheap[5]))
        # Same observation, sampled raw action and prior value for both branches.
        for j in (0,1,2,3):
            if not t.equal(fine[j],cheap[j]):
                raise ValueError(f"not the same parent at field {j}")
        hidden=net.actor[:-1](fine[0])
        err=(fine[1]-net.actor(fine[0]))*(-2*net.logstd).exp()
        sensitivity=(hidden.square().sum(1)+1)*err.square().sum(1)
        y=(dx+dv).square()
        return t.stack((y,y*sensitivity),1),t.stack((dx,dv,(fine[9]!=cheap[9]).float(),
                                                    (fine[5]!=cheap[5]).float()),1)
