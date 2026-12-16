"""Replay historical failures with the unmodified limits and report every mode."""
import gc
from p03.cmd_common import check_job
from p08 import v3_order,v3_reduce,v2_physics
from p08.fast_graph_test import values,rollout,compare
from p08.v3_validate import mode

def historical(save):
    cfg=check_job('track',7321)
    switches={'stock':(False,False,False,False),'joints':(True,False,False,False),
              'contact':(False,True,False,False),'order':(True,True,False,False),
              'grad':(True,True,False,True),'cone':(True,True,True,False),'fixed':(True,True,True,True)}
    for name,(j,c,h,g) in switches.items():
        with v3_order.setting(joints=j,contacts=c),v3_reduce.setting(h,g):
            rows={}
            for seed in (8181,8182):
                inputs=values(1024,12,seed)
                off=512 if seed==8181 else 0
                params=tuple(v[:,off:off+512].copy()for v in inputs)
                a,at=rollout(params,cfg,False);gc.collect()
                b,bt=rollout(params,cfg,False);gc.collect()
                both,jt=rollout(inputs,cfg,False);gc.collect()
                rows[seed]=dict(aa=compare(a,b),ab=compare(a,v2_physics.split(both,off//512)),
                                timing=[at,bt,jt])
            save('raw-'+name,rows)

def bounded(save):
    cfg=check_job('track',7321)
    inputs=values(1024,20,8182)
    params=tuple(x[:,:512].copy()for x in inputs)
    with mode('fixed'):
        ref,_=rollout(params,cfg,False)
    gc.collect()
    for name in ['fixed','tail','early','h64','tail64','notile','unordered','contact_only','stock']:
        with mode(name) as counts:
            a,at=rollout(params,cfg,False);gc.collect()
            both,jt=rollout(inputs,cfg,False);gc.collect()
            save('ablate-'+name,dict(compare_fixed=compare(ref,a),
                 cross=compare(a,v2_physics.split(both,0)),timing=[at,jt],counts=counts))
