"""Paired identical-state probes. Observe the first disagreement at 5 kHz.
Compare contact identity by geometry, not by its temporary global pool index.
"""
import numpy as np
import torch
from p07.common import check
from p08.fast_graph_test import values
from p08.v3_validate import mode

def samples(seed):
    action,bias,down,_=values(1024,12,seed)
    off=512 if seed==8181 else 0
    return [torch.as_tensor(x[0,off:off+512].copy(),device='cuda') for x in (action,bias,down)]

def first(seed=8182,backend='stock',limit=100):
    from p03.cmd_common import Plant,check_job
    from p02x.gpu import wp,mw
    cfg=check_job('track',7321)
    models=[]
    with mode(backend):
        for _ in range(2):
            s=Plant(512,cfg)
            with wp.ScopedCapture() as cap:mw.step(s.model,s.data)
            s.one=cap.graph
            a,b,y=samples(seed)
            u=s.neutral+s.scale*a;u[:,::3]+=b[:,None]
            s.u.copy_(u.clamp(s.lo,s.hi));s.wrench[:,s.body,2]=-y
            models.append(s)
    one,two=models
    check(all(torch.equal(getattr(one,k),getattr(two,k)) for k in ('q','v','u','wrench')),'initial condition')
    def expose(s):
        d=s.data;e=d.efc
        def z(a):return wp.to_torch(a)
        order=z(e.id)[:,:36]
        ix=torch.arange(order.shape[1],device='cuda')[None,:]
        active=ix<z(d.nefc)[:,None]
        contacts=active & (ix>=(z(d.nf)+z(d.nl))[:,None])
        # Compare addresses only after resolving the full world-local geometry pair.
        order=torch.where(active,order,-1)
        ci=torch.where(contacts,order,0).long()
        geom=z(d.contact.geom)[ci]
        identity=torch.where(contacts,1000+100*geom[...,0]+geom[...,1],order)
        return dict(qfrc_smooth=z(d.qfrc_smooth),qacc_smooth=z(d.qacc_smooth),nefc=z(d.nefc),
            row_identity=identity,jacobian=torch.where(active[...,None],z(e.J)[:,:36,:18],0.),
            aref=torch.where(active,z(e.aref)[:,:36],0.),qfrc_constraint=z(d.qfrc_constraint),
            qacc=z(d.qacc),niter=z(d.solver_niter),warm=z(d.qacc_warmstart),v=s.v,q=s.q,warning=s.warning)
    seen={};trace=[]
    for tick in range(1,limit+1):
        for s in models:wp.capture_launch(s.one)
        a,b=map(expose,models)
        stats=torch.stack([(a[k]!=b[k]).reshape(512,-1).any(1).sum() for k in a]).cpu().tolist()
        for k,n in zip(a,stats):
            if n and k not in seen:
                x,y=a[k],b[k]
                seen[k]=dict(tick=tick,worlds=n,max_abs=float((x-y).abs().max()))
        trace.append((tick,int(a['nefc'].max()),int(b['nefc'].max())))
        check(max(trace[-1][1:])<=36 and not a['warning'].any() and not b['warning'].any(),'diagnostic row bound')
        if 'v' in seen:break
    return dict(seed=seed,backend=backend,steps=tick,initial_equal=True,first=seen,peak_rows=max(max(x[1:])for x in trace),
        scope='Two independently created 512-world systems, same first action. One physical step per graph. Stop at first qvel divergence or after one action.')
