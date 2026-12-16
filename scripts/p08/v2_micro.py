"""Diagnostic only. Record all ten substeps between normal 500 Hz endpoints."""
from pathlib import Path
import gc,json
import numpy as np
from p08.fast_graph_test import values
from p03.cmd_common import Plant,check_job
from p07.objectives import Trace
from p07.common import check,put
from p02x.gpu import wp
import torch

@wp.kernel
def contact_flags(ids:wp.array(dtype=wp.vec2i), worlds:wp.array(dtype=int),
                  count:wp.array(dtype=int),feet:wp.array(dtype=int),out:wp.array2d(dtype=int)):
    t=wp.tid()
    if t<count[0]:
        for k in range(4):
            if ids[t][0]==feet[k] or ids[t][1]==feet[k]:
                wp.atomic_add(out,worlds[t],k,1)

def take(sim,params,sl):
    act,bias,down,resets=params
    a,b,c,m=[torch.as_tensor(q[:,sl].copy(),device='cuda')for q in params]
    s=sim
    d=s.data
    tr=Trace(s)
    feet=wp.to_torch(tr.feet).long()
    plane=s.model.geom_pos.numpy().reshape(-1,3)[0,2]
    xyz=wp.to_torch(d.geom_xpos)
    ef=wp.zeros((s.n,4),dtype=int)
    flags=wp.to_torch(ef)
    force=torch.zeros(10,s.n,4,device='cuda')
    num=torch.empty_like(force,dtype=torch.int32)
    center=torch.empty_like(force)
    def update(i):
        s.mw.step(s.model,d)
        tr.f.zero_();ef.zero_()
        tr.support.contact_force(s.model,d,tr.ids,True,tr.six)
        wp.launch(tr.total,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,tr.feet,tr.six,tr.f])
        wp.launch(contact_flags,dim=d.naconmax,inputs=[d.contact.geom,d.contact.worldid,d.nacon,tr.feet,ef])
        force[i].copy_(tr.ft);num[i].copy_(flags);center[i].copy_(xyz[:,feet,2])
    update(0)
    with wp.ScopedCapture()as cap:
        for i in range(10):update(i)
    s.reset(torch.ones(s.n,dtype=torch.bool,device='cuda'))
    check(torch.equal(s.q,s.q0.expand_as(s.q)) and torch.equal(s.v,s.v0.expand_as(s.v)),'initial reset')
    f=[];h=[];g=[];v=[]
    for j in range(len(a)):
        if resets[j,sl].any():s.reset(m[j])
        desired=s.neutral+s.scale*a[j];desired[:,::3]+=b[j,:,None]
        s.u.copy_(desired.clamp(s.lo,s.hi));s.wrench[:,s.body,2]=-c[j]
        s.warning.zero_()
        for _ in range(10):
            wp.capture_launch(cap.graph)
            f.append(force.clone());h.append(num.clone());g.append(center.clone())
        v.append(s.v.clone())
    wp.synchronize()
    data=[torch.cat(seq).cpu().numpy()for seq in (f,h,g)]
    return data[0],data[1],data[2]-.022-float(plane),torch.stack(v).cpu().numpy()

def pair(a,b):
    f,k,z,v=a;g,l,h,w=b
    y=(f.astype('f8')-g)
    i,wid,foot=map(int,np.unravel_index(abs(y[9::10]).argmax(),y[9::10].shape))
    i=i*10+9
    mask=(slice(max(0,i-12),min(len(y),i+13)),wid,foot)
    def rows(x):return x[mask].astype(float).round(7).tolist()
    diff=y[:,wid,foot]
    win=slice(max(0,i-50),min(len(y),i+51))
    def metrics(rate):
        x=diff[rate-1::rate];return dict(peak_difference_sample_N=float(abs(x).max()),
            signed_impulse_difference_Ns=float(x.sum()*.0002*rate),contact_mismatch=int(
              ((f[rate-1::rate,wid,foot]>=14.917486248)!=(g[rate-1::rate,wid,foot]>=14.917486248)).sum()))
    hit=(abs(y)>1.4917486248)
    idx=np.flatnonzero(hit.any((1,2)))
    return dict(world=wid,foot=foot,sample=i,first_large=int(idx[0]) if len(idx) else None,
        large_samples=int(hit.sum()),large_worlds=int(hit.any((0,2)).sum()),
        different_contact_count_at_large=int(((k!=l)&hit).sum()),
        max_contacts_per_foot=max(int(k.max()),int(l.max())),
        peak_discrepancy_N=float(abs(y).max()),max_velocity_discrepancy=float(abs(v-w).max()),
        peak_difference_N=float(f[:,wid,foot].max()-g[:,wid,foot].max()),
        local_impulse_difference_Ns=float(diff[win].sum()*.0002),
        gap_a_mm=rows(z*1000.),gap_b_mm=rows(h*1000.),normal_a=rows(f),normal_b=rows(g),
        counts_a=rows(k),counts_b=rows(l),hz500=metrics(10),hz5000=metrics(1))

def run(folder,seeds=(8181,8182),repeats=4):
    out=Path(folder);out.mkdir(exist_ok=True)
    cfg=check_job('track',7321)
    for seed in seeds:
        data=values(1024,12,seed);sl=slice(0,512) if seed==8182 else slice(512,None)
        trials=[]
        for i in range(repeats):
            trials.append(take(Plant(512,cfg),data,sl));gc.collect()
        rows=[dict(a=i,b=j,**pair(trials[i],trials[j])) for i in range(len(trials))for j in range(i)]
        put(out/f'micro-{seed}.json',rows)
        print(seed,[(r['world'],r['foot'],r['sample'],r['large_samples'],r['different_contact_count_at_large'],
            round(r['hz500']['peak_difference_sample_N'],2),round(r['hz5000']['peak_difference_sample_N'],2))for r in rows],flush=True)
