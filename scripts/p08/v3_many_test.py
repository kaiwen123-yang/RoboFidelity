"""Run with PYTHONPATH=scripts python -B -m p08.v3_many_test.

Default CPU-only fixture. --cuda is opt-in for a separate GPU owner.
The synthetic plant tests PPO and snapshots, never qualifies MJWarp.
"""
import argparse
from contextlib import nullcontext, contextmanager
import json
import os
import sys
from unittest.mock import patch


def exact(a,b,path='root'):
    import torch
    if isinstance(a,torch.Tensor):
        assert a.dtype==b.dtype and torch.equal(a,b),path
    elif isinstance(a,dict):
        assert set(a)==set(b),path
        for k,v in a.items():exact(v,b[k],path+'/'+str(k))
    elif isinstance(a,(list,tuple)):
        assert len(a)==len(b),path
        for k,(x,y) in enumerate(zip(a,b)):exact(x,y,path+'/'+str(k))
    else:assert a==b,path


def compare(left,right,updates):
    import numpy as np
    import torch
    def load(d,step):
        return torch.load(d/f'update-{step:06d}.pt',map_location='cpu',weights_only=True)
    for step in {1,updates}:
        a,b=load(left,step),load(right,step)
        for k in ('actor','critic','aux','logstd','optimizer','cuda_rng','rng',
                  'episode_serial','previous_gyro','initial_sha256','schedule_sha256'):
            exact(a[k],b[k],k)
    def history(d):
        rows=[json.loads(line)for line in (d/'progress.jsonl').read_text().splitlines()]
        assert len(rows)==updates
        for row in rows:
            for key in ('id','at','elapsed_s','decisions_s','last_update_s','checkpoint',
                        'torch_peak_mib','reserved'):
                row.pop(key,None)
        return rows
    exact(history(left),history(right),'all updates')
    with np.load(left/'audit.npz')as a,np.load(right/'audit.npz')as b:
        assert set(a.files)==set(b.files)
        for k in a.files:
            assert np.array_equal(a[k],b[k]),(right.name,k)
        return sorted(a.files)


@contextmanager
def excited_plant(plant):
    """Only the same-seed synthetic comparison. Keep states and endpoint 10 aligned.
    Each group of four worlds contains a quiet trace, a 2 ms pulse with the
    same final velocity, and two unmodified trajectories. The pulse separates
    mean and peak rewards in real arithmetic, independently of reduction noise.
    """
    step=plant.step
    def response(self,*args,**kw):
        out=step(self,*args,**kw)
        for start in (0,1):
            self.v[start::4,:2]=0.
            self.wp.xy[:,start::4,:]=0.
        self.wp.xy[4,1::4,0]=.125
        return out
    with patch.object(plant,'step',response):
        yield


def test(cuda=False,*,updates=8,update_graph=True,rollout_graph=True,eight=False):
    if not cuda:os.environ['CUDA_VISIBLE_DEVICES']=''
    import torch
    from p08 import fast_vector as v,fast_vector_test as fixture,v3_many
    original=v.train_many
    widths=(8,) if eight else (1,2,4)
    summary={}
    diagnostics={}
    same=[('peak',8012),('swap',8012)]
    def variant(*args,**kw):
        return v3_many.train_many(*args,update_graph=update_graph,
             rollout_graph=rollout_graph,cpu_fixture=not cuda,**kw)
    def route(paths,rev,specs,*args,**kw):
        # Use the pinned independent simulator fixture, including synthetic
        # contacts, asynchronous resets, full gradient history and 512 worlds.
        with patch.object(v,'train_many',original):
            if specs==same:
                with excited_plant(v.Plant):
                    try:
                        compare_group(paths,rev)
                    except Exception:
                        print('V3 same-seed regression failed '+json.dumps(diagnostics,sort_keys=True),
                              file=sys.stderr,flush=True)
                        raise
            return variant(paths,rev,specs,*args,**kw)
    def compare_group(paths,rev):
        def folder(name):
            d=paths[0].parent/name
            d.mkdir()
            return d
        group=same+[('coupled',8012),('band',8012)]
        if eight:group.extend((arm,8013)for arm in ('band','coupled','swap','peak'))
        solos=[folder(f'reference-{i}') for i in range(len(group))]
        refs=[]
        for d,spec in zip(solos,group):
            r=original([d],rev,[spec],updates,audit=True)[0]
            refs.append(r)
            log=[json.loads(line) for line in (d/'progress.jsonl').read_text().splitlines()]
            diagnostics[spec[0] if spec[1]==8012 else spec[0]+'-8013']=dict(seed=spec[1],actor_hash=r['actor_hash'],totals=r['totals'],
                stopped_bonus=[(q['update'],q['bonus'])for q in log if q['counts']['stop']])
        if updates>=8:
            assert all(r['totals']['stop']>0 for r in refs),'no stop commands'
            assert all(r['totals']['locked_windows']>0 for r in refs),'no 101-sample locks'
            assert all(r['totals']['exchange_events']>0 for r in refs),'no exchanges'
            assert diagnostics['peak']['stopped_bonus'][0][1] < diagnostics['coupled']['stopped_bonus'][0][1], 'peak not excited'
            assert all(b==0 for _,b in diagnostics['band']['stopped_bonus']), 'band bonus'
            assert any(b>0 for _,b in diagnostics['swap']['stopped_bonus']), 'swap not excited'
            assert len({r['actor_hash']for r in refs})==len(group),'distinct reward and seed paths'
        for n in widths:
            places=[folder(f'w{n}-{i}') for i in range(n)]
            rows=variant(places,rev,group[:n],updates,audit=True)
            for i,(r,p)in enumerate(zip(rows,places)):
                assert r['actor_hash']==refs[i]['actor_hash'],(n,group[i],r['actor_hash'])
                assert r['optimizer_steps']==32*updates
                assert r['policy_decisions']==16384*updates
                audit=compare(solos[i],p,updates)
            stats=json.loads((places[0]/'v3.json').read_bytes())
            assert stats['optimizer_steps']==(n*updates*32 if update_graph else 0)
            assert stats['capture_count']==(n if cuda and update_graph else 0)
            assert len(stats['rollout_blocks'])==(2*n if rollout_graph else 0)
            assert all(r['calls']==updates*32 and r['captured']==cuda
                       for r in stats['rollout_blocks'])
            summary[n]=dict(lanes=n,updates=updates,optimizer_steps_per_lane=32*updates,
                            audit_fields=len(audit),actor_hashes=[r['actor_hash'] for r in rows])
    stream=torch.cuda.stream(torch.cuda.Stream()) if cuda else nullcontext()
    with stream,patch.object(v,'train_many',route):
        fixture.test(use_cuda=cuda,qualification=cuda)
    assert original is v.train_many and set(summary)==set(widths)
    return dict(device='cuda' if cuda else 'cpu',rollout_graph=rollout_graph,
                update_graph=update_graph,synthetic_only=True,comparisons=summary,references=diagnostics)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--cuda',action='store_true')
    cli.add_argument('--updates',type=int,default=8)
    cli.add_argument('--eight',action='store_true')
    cli.add_argument('--no-update-graph',action='store_true')
    cli.add_argument('--no-rollout-graph',action='store_true')
    opt=cli.parse_args()
    print(json.dumps(test(opt.cuda,eight=opt.eight,updates=opt.updates,update_graph=not opt.no_update_graph,
                          rollout_graph=not opt.no_rollout_graph),allow_nan=False))
