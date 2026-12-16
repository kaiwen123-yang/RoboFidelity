"""Short P08 eligibility test. Independent original 512-world lanes are the
reference for every candidate, including the combined 1024-world graph.
This is an open-loop regression; PPO and runtime are separate gates.
"""
import gc
import hashlib
import json
import numpy as np
from p08.fast_graph import require
from p08.fast_graph_test import values, rollout, compare

N=512
# Fixed endpoints and all discrete policy/reward events must agree exactly.
HARD=('u','tick','warn','fall','bad','swap','support','locked','held','sustained')
# Raw sensor threshold crossings also have an A/A noise budget. No budget
# when the original repeat showed zero differences. No pooled pass rates.
RAW=('contact','unloaded','quiet')
# Unit ceilings for max and RMS; a second limit below uses the original A/A.
# q contains metres, unit quaternion components and rad, v contains m/s and
# rad/s. Fz maximum is 1% of nominal body weight. This is a development gate.
LIMITS={'q':(.001,5.e-5),'v':(.05,.002),'fz':(1.4917486248,.05),
        'xy':(.002,.0001),'up':(.0005,3.e-5),'label':(.01,.0005),
        'quality':(.03,.001),'bonus':(.01,.0005)}
RATIO=2.
RAW_FRAC=1.e-4


def digest(arrays):
    h=hashlib.sha256()
    for x in arrays:
        h.update(repr((x.shape,x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def split(obs,i):
    sl=slice(i*N,(i+1)*N)
    # Only tr and xy have the 10 inner 500 Hz endpoints before the world axis.
    return {k:(x[:,:,sl] if k in ('fz','xy') else x[:,sl]) for k,x in obs.items()}


def measure(a,b):
    out=compare(a,b)
    out['sustained']=dict(changed=int(np.count_nonzero(a['label'][...,4:]!=b['label'][...,4:])))
    return out


def thresholds(refs,aa):
    th={}
    for k,(max_cap,rms_cap) in LIMITS.items():
        scale=max(1.,*(float(np.abs(r[k]).max()) for r in refs))
        eps=float(np.finfo(np.float32).eps)*scale
        th[k]={metric:min(cap,max(ulps*eps,RATIO*max(x[k][metric]for x in aa)))
               for metric,cap,ulps in [('max_abs',max_cap,8.),('rms',rms_cap,2.)]}
    for k in RAW:
        x=refs[0]['xy'] if k=='quiet' else refs[0]['fz']
        size=x.size//2 if k=='quiet' else x.size
        th[k]=dict(size=int(size),changed=min(int(size*RAW_FRAC),int(RATIO*max(r[k]['changed'] for r in aa))))
    return th


def failures(delta,th):
    bad=[k for k in HARD if delta[k]['changed']]
    bad.extend(k for k in RAW if delta[k]['changed']>th[k]['changed'])
    for k in LIMITS:
        for metric in ('max_abs','rms'):
            if delta[k][metric]>th[k][metric]:bad.append(k+'.'+metric)
    return bad


def physical(steps=16,seed=8011):
    from p03.cmd_common import check_job
    import torch
    require(12<=steps<=24,'fixed short probe length')
    torch.set_num_threads(1)
    cfg=check_job('track',7321)
    full=values(2*N,steps,seed)
    parts=[tuple(np.ascontiguousarray(x[:,i*N:(i+1)*N]) for x in full)for i in range(2)]
    require(all(np.array_equal(x,np.concatenate((a,b),axis=1))for x,a,b in zip(full,*parts)),
            'input split')
    for a,b,d,m in parts:
        require(np.any(a) and np.any(b) and np.any(d>0.) and
                int(m.any(1).sum())==3 and not m.all(1).any(),'probe perturbations')
    def one(inputs,graph):
        try:
            x,t=rollout(inputs,cfg,graph)
            require(t['ticks']==steps*10,'feedback count')
            require(bool((x['fz']>=14.917486248).any()) and bool((x['fz']<1.).any()),'contact range')
            if graph:
                g=t['graph']
                require(g['capture_count']==1 and g['replays']==steps-1 and
                    g['physics_substeps']==steps*100,'graph clocks')
            return x,t
        finally:
            gc.collect()
    refs=[];baseline=[];aa=[];repeat=[]
    for x in parts:
        y,t=one(x,False);refs.append(y);baseline.append(t)
    for x,y in zip(parts,refs):
        z,t=one(x,False);aa.append(measure(y,z));repeat.append(t)
        del z
    th=thresholds(refs,aa)
    original_faults=[failures(d,th)for d in aa]
    result=dict(seed=seed,steps=steps,worlds_per_lane=N,inputs_sha256=digest(full),
        lane_sha256=[digest(x)for x in parts],reset_counts=[int(x[-1].sum())for x in parts],
        baseline=baseline,repeat=repeat,aa=aa,limits=th,original_violations=original_faults,
        hard=list(HARD),raw=list(RAW),raw_fraction_limit=RAW_FRAC,aa_factor=RATIO,
        scope='Two original lanes repeated. Per-lane bounds frozen using only A/A worst across lanes, plus float32 tolerance and absolute caps. No discrepancy allowed for hard outcomes. Raw threshold counts also capped at one in 10000. No training or speed authorization.')
    for mode in ('vector','graph','both'):
        try:
            if mode=='graph':
                trials=[one(p,True)for p in parts]
                obs=[t[0]for t in trials];timing=[t[1]for t in trials]
            else:
                bulk,t=one(full,mode=='both')
                obs=[split(bulk,i) for i in range(2)];timing=[t]
            ab=[measure(x,y)for x,y in zip(refs,obs)]
            bad=[failures(d,th)for d in ab]
            exact=all(v['changed']==0 for d in ab for v in d.values())
            result[mode]=dict(passed=not any(bad) and not any(original_faults),exact=exact,
                violations=bad,ab=ab,timings=timing)
            del obs
            if mode=='graph':del trials
            else:del bulk
        except (ValueError,RuntimeError,AssertionError) as e:
            result[mode]=dict(passed=False,exact=False,error=type(e).__name__+': '+str(e)[:1500])
    json.dumps(result,allow_nan=False)
    return result


if __name__=='__main__':
    print(json.dumps(physical(),allow_nan=False))
