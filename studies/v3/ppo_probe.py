"""Local WSL one-update diagnostic. No W61, ticket, upload or D57 code path.
Use the unpacked local asset fixture as PYTHONPATH, see the study. The 4.1 branch
is an offline compatibility test, never a qualification of the new engine.
"""
import os,sys,json,time,hashlib,tempfile,gc,fcntl
from pathlib import Path
from contextlib import ExitStack,redirect_stdout
from unittest.mock import patch
import numpy as np
import torch
from p02x import resident
base=Path(os.environ.get('RF_FIXTURE_ROOT', Path(__file__).resolve().parents[2]/'assets'/'go2')).resolve()
assert 'microsoft' in os.uname().release.lower() and resident.ROOT.parent==base
assert os.environ['CODEX_HOOK']=='0' and os.environ['W61_SLOTS']=='local-dev-5080'
lock=(base/'local-5080.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
resident.OLD=base/'MCP-RL-p01-runtime'
resident.head=lambda:'local-check-only'
from p02x import gpu,rigid_train
from p07 import common
common.revision=resident.head
from p08 import v3_many,v3_worker,v3_order,v3_reduce
torch.set_num_threads(1)
gpu.wp.config.kernel_cache_dir=os.environ['WARP_CACHE_PATH']
assert '5080' in torch.cuda.get_device_name()
assert gpu.mj.__version__=='4.0.0' and gpu.wp.__version__=='1.20.0'
ver=gpu.mw.__version__
mode=sys.argv[1]
holdout=len(sys.argv)>2 and sys.argv[2]=='reset'
intervene=len(sys.argv)>2 and sys.argv[2]=='intervene'
rounds=12 if holdout else 1
flag={'default':0,'v3':0,'all':7,'both':3,'contacts':1,'constraints':2}[mode]
assert ver in ('4.1.0','4.0.0') and (mode!='v3' or ver=='4.0.0')
assert rigid_train.qualification()['passed'] # historical fixture files only
old=gpu.ET.tostring
def localxml(*a,**kw):
    x=old(*a,**kw)
    return x.replace('/root/autodl-tmp/MCP-RL/work/assets/go2/',str(base)+'/MCP-RL/work/assets/go2/') if isinstance(x,str) else x
make=gpu.make
configured=[]
def set_flags(*a,**kw):
    result=make(*a,**kw)
    m=result[1]
    if flag:m.opt.deterministic=flag
    assert int(m.opt.deterministic)==flag
    configured.append(result[2].nworld)
    return result
def arrays_diff(a,b):
    assert a.shape==b.shape and a.dtype==b.dtype and np.isfinite(a).all() and np.isfinite(b).all()
    x=np.ascontiguousarray(a).reshape(-1).view('u1')
    y=np.ascontiguousarray(b).reshape(-1).view('u1')
    neq=(x!=y).reshape((*a.shape,-1)).any(-1)
    changed=np.flatnonzero(neq.reshape(len(a),-1).any(1))
    z=np.abs(a.astype('f8')-b.astype('f8'))
    return [int(changed[0]+1) if len(changed) else None,int(neq.sum()),float(z.max()),float(z[0].max())]
def digest(a):
    h=hashlib.sha256()
    for k,v in sorted(a.items()):
        h.update(repr((k,v.dtype.str,v.shape)).encode())
        h.update(v.tobytes())
    return h.hexdigest()
def train(seeds):
    i=seeds.index(8015 if holdout else 8111)
    tasks=[('coupled',seed) for seed in seeds] if not holdout else [({8013:'peak',8014:'swap',8015:'coupled',8016:'band'}[seed],seed) for seed in seeds]
    cache={}
    with tempfile.TemporaryDirectory(prefix='v3-local-study-') as scratch:
        paths=[Path(scratch)/('probe-'+str(seed)) for seed in seeds]
        for p in paths:p.mkdir()
        save=np.savez_compressed
        def read_audit(path,*args,**arrays):
            if Path(path).name!='audit.npz':return save(path,*args,**arrays)
            if Path(path).parent==paths[i]:
                cache.update({k:np.asarray(v).copy() for k,v in arrays.items()})
        with patch.object(np,'savez_compressed',read_audit),open(os.devnull,'w') as sink,redirect_stdout(sink):
            rows=v3_many.train_many(paths,'local-check-only',tasks,updates=rounds,audit=True,
                                    update_graph=not intervene,rollout_graph=not intervene)
        r=rows[i]
        assert r['optimizer_steps']==32*rounds and r['policy_decisions']==16384*rounds
        initial=json.loads((paths[i]/'start.json').read_bytes())
        cp=torch.load(paths[i]/f'update-{rounds:06d}.pt',map_location='cpu',weights_only=True)
        if holdout:
            receipt=v3_worker.certify(paths[i],r,'coupled',8015,12,'local-check-only')
            info=dict(certified=receipt['hash'],log=receipt['state']['log'],
                first_cp=receipt['state']['states']['1'],serial_curve=cache['serial'].sum(1).astype(int).tolist(),
                parameters_by_round=[digest({'p':v}) for v in cache['parameters']])
        else:info={}
        s={k:v3_worker.digest(cp[k]) for k in ('actor','critic','aux','logstd','optimizer','rng','cuda_rng','episode_serial','previous_gyro')}
        assert len(cache)>=22 and len(cache['gradient'])==32 and len(cache['v'])==32
        return cache,dict(seeds=seeds,qv=initial['initial_state_sha256'],start=initial['initial_sha256'],
             plan=initial['schedule_sha256'],state=s,record_sha=digest(cache),actor_hash=r['actor_hash'],
             totals=r['totals'],training_s_instrumented=r['elapsed_s'],**info)
if intervene:
    from p08 import fast_vector as fv
    from p06.support import Evidence
    assert mode=='default' and ver=='4.1.0' and not holdout
    study=dict(scope='offline causal replay, single 8111, eager network, no PPO retuning',
               columns=['first unequal leading index (1-based)','unequal scalars','max absolute','max absolute in first slice'])
    def diff(a,b):return {k:arrays_diff(v,b[k]) for k,v in a.items()}
    def rowdata(z,row):
        return dict(actor=row['actor_hash'],sha=digest(z),state=row['state'],totals=row['totals'])
    class Override(Evidence):
        def __init__(self,n,device):
            super().__init__(n,device)
            self.tick=0
            self.labels=torch.as_tensor(donors[x]['labels'],device=device)
            self.swap=torch.as_tensor(donors[y]['swap'],device=device)
        def read(self,trace,moving):
            lab,q,s,sup=super().read(trace,moving)
            i=self.tick
            self.tick+=1
            return self.labels[i].clone(),q,self.swap[i].clone(),sup
    with patch.object(gpu.ET,'tostring',localxml),patch.object(gpu,'make',set_flags):
        donors={};study['donors']={}
        for k in 'AB':
            z,row=train([8111]);donors[k]=z;study['donors'][k]=rowdata(z,row)
        study['natural_diff']=diff(donors['A'],donors['B'])
        print('donor differences',study['natural_diff']['swap'],study['natural_diff']['labels'])
        flag=2
        study['base_flag']=flag
        study['replay']={};out={}
        for pair in ('AA','BA','AB','BB','AA2'):
            x,y=pair[:2]
            with patch.object(fv,'Evidence',Override):
                z,row=train([8111])
            assert np.array_equal(z['labels'],donors[x]['labels']) and np.array_equal(z['swap'],donors[y]['swap'])
            out[pair]=z
            study['replay'][pair]=rowdata(z,row)
            print(pair,row['actor_hash'][:12],flush=True)
        study['comparisons']={}
        for i,j in [('AA','AA2'),('AA','BA'),('AA','AB'),('AA','BB'),('BA','BB'),('AB','BB')]:
            outdiff=diff(out[i],out[j])
            for k in ['q','v','force','xy','logits','raw','ctrl','obs','done','terminal','perm','plan','serial','cuda_rng']:
                assert outdiff[k][1]==0,(i,j,k)
            study['comparisons'][i+'-'+j]=outdiff
    assert len(configured)==7 and all(t==512 for t in configured)
    Path('intervention-4.1.0.json').write_text(json.dumps(study,indent=1,allow_nan=False)+'\n')
    sys.exit(0)

layouts=[[8111],[8111],[8111,8112,8113,8114],[8111,8128,8129,8130],[8128,8129,8130,8111]]
if holdout:layouts=[[8015],[8013,8014,8016,8015]]
data=dict(gpu=torch.cuda.get_device_name(),mw=ver,mode=mode,flag=flag,torch=str(torch.__version__),
      scope='one PPO update, same CUDA graph trainer, local diagnostic, 8111 only',
      columns=['first differing leading index (one-based)','changed scalar count','max absolute','max absolute at leading index 1'],
      rows=[])
if holdout:data.update(scope='12 rounds, 8015 coupled solo vs slot 3 with 8013 peak, 8014 swap, 8016 band, gradients only round 1')
with ExitStack() as ctx:
    ctx.enter_context(patch.object(gpu.ET,'tostring',localxml))
    ctx.enter_context(patch.object(gpu,'make',set_flags))
    if mode=='v3':
        ctx.enter_context(v3_order.setting())
        ctx.enter_context(v3_reduce.setting())
    for i,seeds in enumerate(layouts):
        gc.collect();torch.cuda.empty_cache()
        z,row=train(seeds)
        if i==0:
            anchor=z
            data['shapes']={k:list(v.shape) for k,v in anchor.items()}
        assert anchor.keys()==z.keys()
        row['versus_first']={k:arrays_diff(v,z[k]) for k,v in anchor.items()}
        data['rows'].append(row)
        print(ver,mode,i,seeds,row['actor_hash'][:12],{k:v[0] for k,v in row['versus_first'].items() if v[0]},flush=True)
assert configured==[len(g)*512 for g in layouts]
data['widths']=configured
name='reset' if holdout else 'ppo'
Path(f'{name}-{ver}-{mode}.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n',encoding='utf8')
