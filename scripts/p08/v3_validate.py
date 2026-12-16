"""Stack-local development gates. Never consumes or publishes a D57 ticket."""
from contextlib import contextmanager
import gc,hashlib,json
import numpy as np
from p07.common import check
from p08 import v3_order,v3_reduce,v3_solver,v3_profile
from p08.fast_graph_test import compare,rollout,values

@contextmanager
def mode(name='fixed'):
    v3_profile.local()
    check(name in ('fixed','fused','orderonly','unordered','contact_only','notile',*v3_solver.MODES),'mode')
    with v3_order.setting(joints=name not in ('stock','unordered','contact_only'),
                          contacts=name not in ('stock','unordered')), \
         v3_reduce.setting(cone=name not in ('stock','orderonly'),grad=name not in ('stock','orderonly','notile'),fused=name=='fused'), \
         v3_solver.setting(name if name in v3_solver.MODES else 'stock') as counts:
        yield counts

def tensor_hash(obs):
    h=hashlib.sha256()
    for k,x in sorted(obs.items()):
        h.update(k.encode());h.update(str((x.dtype,x.shape)).encode());h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

def cross(seed,steps=24,lanes=4,name='fixed'):
    """Compare every retained scalar, including asynchronous resets, by lane.
    First/last calls have the same width. Independent process RNG is unused here.
    """
    from p03.cmd_common import check_job
    from p08.fast_equiv import split,digest
    cfg=check_job('track',7321)
    check(lanes in (2,4,8)and steps>=16,'independent stopped segment')
    inputs=values(512*lanes,steps,seed)
    warnings=[]
    def run(x):
        out,t=rollout(x,cfg,False)
        warnings.append(int(np.count_nonzero(out['warn'])))
        gc.collect()
        return out
    def subset(i):return tuple(np.ascontiguousarray(x[:,i*512:(i+1)*512]) for x in inputs)
    with mode(name):
        batched=run(inputs)
        records=[]
        for i in range(lanes):
            x=run(subset(i))
            y=split(batched,i)
            records.append(dict(solo=tensor_hash(x),batch=tensor_hash(y),
                                differences={k:v for k,v in compare(x,y).items() if v['changed']}))
        rev=tuple(np.concatenate([subset(i)[k] for i in reversed(range(lanes))],axis=1) for k in range(len(inputs)))
        other=run(rev)
        for i,r in enumerate(records):
            r['reversed_batch']=tensor_hash(split(other,lanes-1-i))
            r['exact']=r['batch']==r['solo']==r['reversed_batch']
    return dict(seed=seed,steps=steps,lanes=lanes,mode=name,inputs=digest(inputs),
                fields=list(batched),warnings=warnings,results=records,exact=all(r['exact'] for r in records))

def closed(paths,seed,expected,swap,mode_name='fixed'):
    from p08 import v2_closed
    with mode(mode_name):
        r=v2_closed.run(paths,seed=seed,expected=expected,swap=swap)
    for m in r['models'].values():
        a=m.pop('cases')
        hashes={k:hashlib.sha256(json.dumps(v,sort_keys=True,allow_nan=False).encode()).hexdigest()for k,v in a.items()}
        m['hashes']=hashes
        m['case_exact']=len(set(hashes.values()))==1
        m['world_338']={k:{z:v[z][338-64] for z in ('speed','strict','restart_margin_mps')}for k,v in a.items()}
        if not m['case_exact']:m['differences']={k:sum(x!=y for x,y in zip(v,a['batch'][k]))for k,v in a['a'].items() if v!=a['batch'][k]}
    r['exact']=all(v['case_exact'] for v in r['models'].values())
    r['mode']=mode_name
    return r
