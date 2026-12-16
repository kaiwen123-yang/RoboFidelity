"""P08 repeatability study: same MJWarp physical equations for AA, AB and BB.
The optional diagnostics are local only. No solver knob changes in production.
"""
from contextlib import contextmanager
import numpy as np
import json,os,gc,time,hashlib
from p08.fast_graph_test import values,rollout
from p08.fast_equiv import split,digest
from p03.cmd_common import check_job
from p07.common import check
N=512
@contextmanager
def setting(mode):
    from p02x import gpu
    check(mode in ('stock','atomic','tolerance','atomic_tolerance'),'setting')
    old=gpu.make
    def make(*args,**kwargs):
        out=old(*args,**kwargs)
        model=out[1]
        if 'atomic' in mode:model.opt.deterministic=4
        if 'tolerance' in mode:model.opt.tolerance.fill_(1.e-6)
        return out
    if mode!='stock':
        check(os.getenv('W61_SLOTS')=='local-dev-5080','diagnostic only')
        gpu.make=make
    try:yield
    finally:gpu.make=old

def delta(a,b):
    def count(k):return int(np.count_nonzero(a[k]!=b[k]))
    def maxabs(k):return float(np.max(np.abs(a[k]-b[k])))
    hard={k:count(k)for k in ('tick','u','warn','bad','fall','swap','support','locked')}
    f,h=[v['fz'].reshape(-1,N,4).astype('f8')for v in (a,b)]
    diff=f-h
    n,i,j=map(int,np.unravel_index(np.abs(diff).argmax(),f.shape))
    # First and last high-speed samples can straddle a discrete boundary.
    sl=slice(max(0,n-3),min(len(f),n+4))
    ef=np.abs(diff)
    critical=np.flatnonzero(ef[:,i,j]>.05*149.17486248)
    def profile(x):return np.round(x[sl,i,j],6).tolist()
    def peak_impulse(x):
        return .002*np.maximum(x[1:]+x[:-1],0.).max(0)
    def rms(x):return float(np.mean(np.square(x))**.5)
    def rate(x):return float(np.count_nonzero(x)/x.size)
    # Signed integrated error and per-foot peak differences.
    impulse=diff.sum(0)*.002
    peaks=f.max(0)-h.max(0)
    avg=float(peaks.mean())
    p4=peak_impulse(f)-peak_impulse(h)
    per_world=np.max(ef,axis=(0,2))
    mismatch=(f>=14.917486248)!=(h>=14.917486248)
    off=(f<1.)!=(h<1.)
    flips=(a['label'][...,4:]!=b['label'][...,4:])
    first=np.flatnonzero((ef>0).any((1,2)))
    return dict(hard=hard,max_q=maxabs('q'),max_v=maxabs('v'),max_xy=maxabs('xy'),
        q_rms=rms(a['q']-b['q']),v_rms=rms(a['v']-b['v']),
        first_fz_sample=int(first[0])if len(first)else None,
        max_fz=float(ef.max()),rms_fz=rms(diff),n_fz=int(f.size),
        fz_gt_limit=int((ef>1.4917486248).sum()),worlds_gt_limit=int((per_world>1.4917486248).sum()),
        contact_flips=int(mismatch.sum()),off_flips=int(off.sum()),sustained_flips=int(flips.sum()),
        held_flips=count('held'),quiet_flips=int(np.count_nonzero(((a['xy']**2).sum(-1)<=.05**2)!=((b['xy']**2).sum(-1)<=.05**2))),
        peak_delta_mean_N=avg,peak_mae_N=float(abs(peaks).mean()),peak_max_delta_N=float(abs(peaks).max()),
        peak4_mae_Ns=float(abs(p4).mean()),peak4_max_delta_Ns=float(abs(p4).max()),
        signed_impulse_mean_Ns=float(impulse.mean()),impulse_mae_Ns=float(abs(impulse).mean()),
        impulse_max_Ns=float(abs(impulse).max()),mean_bonus_delta=float(np.mean(a['bonus']-b['bonus'])),
        max_case=dict(feedback_index=n,world=i,foot=['FL','FR','RL','RR'][j],sample_start=sl.start,
          a=profile(f),b=profile(h),peak_a=float(f[:,i,j].max()),peak_b=float(h[:,i,j].max()),
          at_peak_a=int(f[:,i,j].argmax()),at_peak_b=int(h[:,i,j].argmax()),
          summed_signed_difference_Ns=float(impulse[i,j]),above_5pct_bw=int(len(critical)),
          crosses_at_max=bool(mismatch[n,i,j]),off_crosses_at_max=bool(off[n,i,j])))

def one(seed,mode='stock',steps=12,full=True):
    cfg=check_job('track',7321)
    whole=values(1024,steps,seed)
    parts=[tuple(np.ascontiguousarray(x[:,i*N:i*N+N]) for x in whole) for i in range(2)]
    rows=[];timings=[]
    with setting(mode):
        for name in (['a','a2','b','b2'] if full else ['a','a2','b']):
            gc.collect()
            if name[0]=='a':
                trial=[rollout(p,cfg,False)for p in parts]
                rows.append([y[0]for y in trial]);timings.append(sum(y[1]['steady_s']for y in trial))
            else:
                x,t=rollout(whole,cfg,False)
                rows.append([split(x,i)for i in range(2)]);timings.append(t['steady_s'])
    out=dict(seed=seed,mode=mode,steps=steps,worlds=N,input=digest(whole),timings=timings)
    for name,j,k in [('aa',0,1),('ab',0,2),('bb',2,3),('ab2',1,3)]:
        if k<len(rows):out[name]=[delta(rows[j][i],rows[k][i])for i in range(2)]
    return out
def study(folder,modes=('stock','tolerance')):
    from pathlib import Path
    from p07.common import put
    d=Path(folder);d.mkdir(exist_ok=True)
    for mode in modes:
        for seed in (8181,8182):
            f=d/f'{mode}-{seed}.json'
            if f.exists():continue
            case=one(seed,mode)
            put(f,case)
            print(mode,seed,[(k,[(round(r['max_fz'],3),r['contact_flips'],r['sustained_flips'])for r in case[k]])for k in ('aa','ab','bb')],flush=True)
