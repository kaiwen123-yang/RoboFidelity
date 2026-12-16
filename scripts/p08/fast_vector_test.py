"""Local CPU or CUDA regression of the vector PPO coordinator and optimizer.

Run with PYTHONPATH=scripts and python -B -m p08.fast_vector_test [--cuda].
Uses synthetic states and forces. Does not qualify MJWarp or an accelerated
backend. No job files, production runs or publication services are used.
Only --cuda runs the policy arithmetic on an available local GPU.
"""
import os
import argparse
import hashlib
import tempfile
from contextlib import ExitStack,redirect_stdout
from unittest.mock import patch
from pathlib import Path


def test(use_cuda=False,qualification=False):
    if os.environ.get('W61_SLOTS') and not (qualification and use_cuda and os.environ.get('CODEX_HOOK')=='0'):
        raise ValueError('local fixture only')
    if not use_cuda:os.environ['CUDA_VISIBLE_DEVICES']=''
    device='cuda' if use_cuda else 'cpu'
    import numpy as np
    import torch
    from p08 import fast_vector as v,train as original
    from p07 import gait
    from p02x import rigid_train
    torch.set_num_threads(1)
    torch.manual_seed(7)
    # Ensure torch lazy imports see the real Generator class.
    torch.optim.Adam([torch.nn.Parameter(torch.zeros(1))])
    cfg=dict(lr=3.e-4,rollout=32,epochs=4,minibatch=2048)
    def cpu(fn):
        def run(*args,**kwargs):
            if kwargs.get('device')=='cuda':kwargs['device']='cpu'
            return fn(*args,**kwargs)
        return run

    class Sim:
        def __init__(self,n,cfg):
            self.n=n
            self.q0=torch.zeros(19,device=device)
            self.q0[2:4]=torch.tensor([.29,1.],device=device)
            self.q=self.q0.repeat(n,1)
            self.v=torch.zeros((n,18),device=device)
            self.u=torch.zeros((n,12),device=device)
            self.neutral=self.q0[7:]
            self.scale=torch.full((12,),.3,device=device)
            self.idx=torch.arange(n,device=device)%512
            self.tick=0
        def step(self,a,bias,down):
            self.tick+=1
            self.u.copy_(a*self.scale)
            self.u[:,::3]+=bias[:,None]
            self.v[:,6:]=self.u-self.q[:,7:]
            self.q[:,7:]+=.21*self.v[:,6:]
            self.v[:,:3]=.2*self.u[:,:3]
            self.v[:,2]-=.001*down
            self.v[:,3:6]=self.u[:,3:6]
            self.q[:,:2]+=.02*self.v[:,:2]
            self.wp.i+=10
            self.wp.xy.copy_(self.v[:,:2].unsqueeze(0))
            self.wp.tr.zero_()
            pair=(0,3) if self.tick//5%2==0 else (1,2)
            self.wp.tr[:,:,list(pair)]=31.+self.u[:,:2]
            fall=((self.idx*7+self.tick)%137==0) & (a[:,0]>0)
            bad=((self.idx*3+self.tick)%211==0) & (a[:,0]<0)
            warn=(self.idx==self.tick).int()*512
            return torch.ones(self.n,device=device),fall,bad,torch.zeros(self.n,dtype=torch.bool,device=device),warn
        def reset(self,m):
            self.q[m]=self.q0
            self.v[m]=0.

    class Trace:
        def __init__(self,s):
            self.i=0
            self.tr=torch.empty((10,s.n,4),device=device)
            self.xy=torch.empty((10,s.n,2),device=device)
        def synchronize(self):pass

    def nested(a,b):
        if isinstance(a,torch.Tensor):assert torch.equal(a,b)
        elif isinstance(a,dict):
            assert set(a)==set(b)
            for k,x in a.items():nested(x,b[k])
        elif isinstance(a,(tuple,list)):
            assert len(a)==len(b)
            for x,y in zip(a,b):nested(x,y)
        else:assert a==b

    with ExitStack() as ctx:
        base=Path(ctx.enter_context(tempfile.TemporaryDirectory()))
        def folder(k):
            p=base/k
            p.mkdir()
            return p
        if not qualification:ctx.enter_context(patch.dict(os.environ,dict(CODEX_HOOK='0',W61_SLOTS='local-unit-fixture')))
        if not hasattr(hashlib,'file_digest'):
            ctx.enter_context(patch.object(hashlib,'file_digest',lambda f,n:hashlib.new(n,f.read()),create=True))
        if not use_cuda:
            for name in ('tensor','zeros','arange','full','empty','randperm','Generator'):
                ctx.enter_context(patch.object(torch,name,cpu(getattr(torch,name))))
            for obj in (torch.Tensor,torch.nn.Module):
                ctx.enter_context(patch.object(obj,'cuda',lambda self,*a,**kw:self))
            for name,fn in [('manual_seed_all',lambda s:None),('get_rng_state',torch.get_rng_state),
                            ('synchronize',lambda:None),('get_device_name',lambda:'synthetic CPU states'),
                            ('max_memory_allocated',lambda:0),('max_memory_reserved',lambda:0)]:
                ctx.enter_context(patch.object(torch.cuda,name,fn))
        for module in (v,gait):
            for name,fn in [('Plant',Sim),('Trace',Trace),('track_job',lambda *args:cfg),
                            ('provenance',lambda:dict(source='local-unit'))]:
                ctx.enter_context(patch.object(module,name,fn))
        for name in ('PROTOCOL','SPEC','UPDATES','Rewards','SEEDS'):
            ctx.enter_context(patch.object(gait,name,getattr(gait,name)))
        ctx.enter_context(patch.object(rigid_train,'qualification',lambda:dict(passed=True)))
        null=ctx.enter_context(open(os.devnull,'w'))
        specs=[('coupled',8111),('coupled',8112)]
        old=[folder('old0'),folder('old1')]
        new=[folder('new0'),folder('new1')]
        with redirect_stdout(null):
            refs=[original.train(d,'local-unit','probe',a,s) for d,(a,s) in zip(old,specs)]
            rows=v.train_many(new,'local-unit',specs,8,audit=True)
        for k in range(2):
            ref,row=refs[k],rows[k]
            for field in ['signature','actor_hash','initial_sha256','schedule_sha256','counts','totals',
                          'first_warning','mean_reward','optimizer_steps','actor_loss','critic_loss',
                          'grad_norm','curvature_rad2','mirror_residual','contrast','bonus']:
                assert row[field]==ref[field],(k,field,row[field],ref[field])
            assert row['totals']['falls'] and row['totals']['joint_limit_events']
            assert row['totals']['stop'] and row['totals']['exchange_events']
            def ck(d):
                return torch.load(d/'update-000008.pt',map_location='cpu',weights_only=True)
            left,right=ck(old[k]),ck(new[k])
            for field in ('actor','critic','logstd','aux','optimizer','cuda_rng',
                          'episode_serial','previous_gyro'):
                nested(left[field],right[field])
            with np.load(new[k]/'audit.npz') as a:
                assert a['obs'].shape==(32,512,45) and a['force'].shape==(32,10,512,4)
                assert a['gradient'].shape[0]==32 and a['serial'].shape==(8,512)
                assert a['serial'][-1].sum()==row['totals']['falls']+row['totals']['joint_limit_events']
        # Keep local indices, test exact membership isolation with two same-seed treatments.
        switched=[folder('switch0'),folder('switch1')]
        solos=[folder('solo0'),folder('solo1')]
        arms=[('peak',8012),('swap',8012)]
        with redirect_stdout(null):
            sr=v.train_many(switched,'local-unit',arms,2,audit=True)
            one=[v.train_many([d],'local-unit',[a],2,audit=True)[0]for d,a in zip(solos,arms)]
        for i in range(2):
            assert sr[i]['actor_hash']==one[i]['actor_hash']
            with np.load(switched[i]/'audit.npz') as a,np.load(solos[i]/'audit.npz')as b:
                assert set(a.files)==set(b.files)
                for key in a.files:assert np.array_equal(a[key],b[key]),key
        print(f'PASS {device} fixture: 2 independent old versus 2x512, 8 updates x 32 optimizer steps per actor; '
              '2 additional short single-versus-paired reward lanes with every audit tensor equal.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cuda',action='store_true')
    test(parser.parse_args().cuda)
