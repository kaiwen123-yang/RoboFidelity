"""Separate qualification ticket for original vs graph, dual-policy, and combined PPO."""
from pathlib import Path
from contextlib import redirect_stdout
import os,sys,json,time,gc,traceback,statistics as stats,hashlib,importlib
import torch
from p07.common import ROOT,W,read,put,sha,now,revision,check
from p08.fast_graph import enabled
from p08.fast_vector import train_many
from p08 import train as single
from p07 import gait
SEEDS=(8111,8112)
def state(path):
    d=torch.load(path/'update-000008.pt',map_location='cpu',weights_only=True)
    def tensor(t):return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()
    assert all(int(x['step'])==256 for x in d['optimizer']['state'].values())
    assert all(torch.isfinite(t).all() for key in ('actor','critic','aux') for t in d[key].values())
    return dict(cpu=tensor(d['rng']),cuda=tensor(d['cuda_rng']),initial=d['initial_sha256'],
                schedule=d['schedule_sha256'],update=d['update'],optimizer=len(d['optimizer']['state']),
                serial=int(d['episode_serial'].sum()))
def sample(out,rev,mode,tag,seeds):
    importlib.reload(gait)
    paths=[out/f'{tag}-{seed}'for seed in seeds]
    for p in paths:p.mkdir()
    gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t=time.perf_counter()
    with open(os.devnull,'w') as sink,redirect_stdout(sink):
        if mode=='update_graph':
            from p08 import v2_graph
            with v2_graph.enabled() as h:
                rows=[single.train(paths[0],rev,'probe','coupled',seeds[0])]
            graph=h.stats()
            check(graph['capture_count']==1 and graph['optimizer_steps']==256 and graph['replays']==252,
                  'single graph count')
        elif mode in ('base','graph'):
            with enabled(mode=='graph') as h:
                rows=[single.train(paths[0],rev,'probe','coupled',seeds[0])]
            graph=h.stats()
        else:
            rows=train_many(paths,rev,[('coupled',s)for s in seeds],8,graph=mode=='both')
            graph=read(paths[0]/'backend.json')['graph']
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    if mode in ('graph','both'):check(graph['replays']==255 and graph['feedback_ticks']==2560,'graph budget')
    evidence=[]
    for p,r in zip(paths,rows):
        z=state(p)
        q=[json.loads(x)for x in (p/'progress.jsonl').read_text().splitlines()]
        check(len(q)==8 and all(x['update']==i and x['optimizer_steps']==i*32 and x['physics_steps']==i*1638400
             for i,x in enumerate(q,1))and r['optimizer_steps']==256 and r['update']==8,'budget')
        evidence.append(dict(seed=r['seed'],state=z,actor=r['actor_hash'],totals=r['totals'],
              rewards=[x['mean_reward']for x in q],mae=[x['speed_mae']for x in q],
              norms=[x['grad_norm']for x in q],warnings=r['first_warning'],
              checkpoint=r['checkpoint']['sha256'],actions=r['policy_decisions']))
    return dict(mode=mode,seeds=list(seeds),wall_s=elapsed,graph=graph,
        steady_s=sum(x['last_update_s']for x in q[1:]) if mode in ('base','graph','update_graph') else
        read(paths[0]/'backend.json')['update_wall_s']-max(read_start(p)for p in paths),
        reserved_mib=torch.cuda.max_memory_reserved()/2**20,rows=evidence)
def read_start(p):
    with (p/'progress.jsonl').open()as f:return json.loads(f.readline())['elapsed_s']
def run(out,local=False,modes=('base','vector','both','graph','base')):
    rev='local-check-only' if local else revision()
    out.mkdir(exist_ok=True)
    runs=[]
    for b,mode in enumerate(modes):
        groups=[SEEDS] if mode in ('vector','both')else [(i,)for i in SEEDS]
        for idx,ss in enumerate(groups):
            tag=f'check-{b}-{mode}-{idx}'
            put(out/'live.json',dict(at=now(),phase=tag))
            print(now(),tag,ss,flush=True)
            r=sample(out,rev,mode,tag,ss)
            runs.append(r);put(out/'runs.json',runs)
            print(mode,'wall, steady',r['wall_s'],r['steady_s'],[u['totals']['falls']for u in r['rows']],flush=True)
    return runs
