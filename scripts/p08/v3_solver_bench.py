"""Warm repeated A..B/B..A physics-only stress test. Open-loop actions, no PPO."""
from p08.v3_validate import mode,tensor_hash
from p08.fast_graph_test import values,rollout,compare
from p03.cmd_common import check_job
import numpy as np
import gc,statistics as st
from p07.common import check

def bench(n,seed=8421,steps=28):
    check(n in (512,2048) and steps>12,'width/steps')
    ctrl=values(n,steps,seed)
    x=np.random.default_rng(seed).normal(0,.40,size=ctrl[0].shape).astype('f4')
    ctrl=(np.tanh(x),*ctrl[1:])
    cfg=check_job('track',7321)
    candidates=('fixed','stock','early','tail','h64','tail64','fused')
    rows=[];ref=None
    for p in (*candidates,*reversed(candidates)):
        with mode(p):
            obs,t=rollout(ctrl,cfg,False)
        if ref is None:ref=obs
        err=compare(ref,obs)
        r=dict(mode=p,rate=t['decisions_s'],steady_s=t['steady_s'],hash=tensor_hash(obs),
               differences={k:v for k,v in err.items() if v['changed']},
               warnings=int(np.count_nonzero(obs['warn'])),falls=int(np.count_nonzero(obs['fall'])))
        rows.append(r)
        print(n,p,round(r['rate']),r['warnings'],len(r['differences']),flush=True)
        del obs;gc.collect()
    report={}
    for mode_name in candidates:
        parts=[x for x in rows if x['mode']==mode_name]
        rate=[x['rate']for x in parts]
        report[mode_name]=dict(exact=all(x['hash']==rows[0]['hash'] and not x['differences'] for x in parts),
             rate=rate,mean=st.mean(rate),ratio=st.mean(rate)/report['fixed']['mean'] if report else 1.)
    return dict(worlds=n,steps=steps,seed=seed,input_hash=tensor_hash({str(i):v for i,v in enumerate(ctrl)}),
        by_mode=report,runs=rows,scope='Tanh-normal open-loop targets. First 2 actions excluded from rates. Two orders. Fixed is the reference for numerical equality. Not end-to-end training.')
