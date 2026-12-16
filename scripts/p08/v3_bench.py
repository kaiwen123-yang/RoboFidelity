"""Matched real PPO control. Four independent native processes and one shared plant.
Use a dedicated local GPU with the local asset loader. No campaign ticket.
"""
from pathlib import Path
import hashlib,os,sys,time,subprocess,contextlib,json,gc
import torch
from p07.common import check,put,read,revision
from p08 import fast_probe,v3_many,v3_validate,v3_many_test
SEEDS=(8129,8130,8131,8132)
def child(folder,tag,seed,physical):
    from p08.fast_parallel import child as run
    with v3_validate.mode(physical):run(folder,tag,seed)

def checkpoint_match(ref,alt):
    keys=['actor','critic','aux','optimizer','logstd','rng','cuda_rng',
          'initial_sha256','schedule_sha256','episode_serial','previous_gyro']
    bad=[]
    for n in (1,8):
        a,b=(torch.load(p/f'update-{n:06d}.pt',map_location='cpu',weights_only=True) for p in (ref,alt))
        for k in keys:
            try:v3_many_test.exact(a[k],b[k],k)
            except AssertionError as ex:bad.append([n,k,str(ex)[:96]])
    fields=('mean_reward','speed_mae','grad_norm','actor_loss','critic_loss','auxiliary_loss',
            'totals','counts','physics_steps','optimizer_steps')
    rows=lambda p:[json.loads(z)for z in (p/'progress.jsonl').read_text().splitlines()]
    x,y=rows(ref),rows(alt)
    check(len(x)==len(y)==8,'full update sequence')
    diff=[[i,k]for i,(a,b) in enumerate(zip(x,y),1)for k in fields if a[k]!=b[k]]
    return dict(exact=not bad and not diff,checkpoint_differences=bad,log_differences=diff)

def run(out,loader,stages=('fixed-processes','fixed-shared','fixed-eager','stock-processes')):
    v3_validate.v3_profile.local()
    check(sys.flags.optimize==0,'assertions needed')
    out=Path(out);out.mkdir()
    results={};paths={}
    for tag in stages:
        physics,kind=tag.split('-')
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        begin=time.perf_counter()
        if kind=='processes':
            tags=[tag+'-'+str(seed) for seed in SEEDS]
            procs=[]
            try:
                for job,seed in zip(tags,SEEDS):
                    cmd=[sys.executable,'-B','-u',str(loader),str(out),job,str(seed),physics]
                    procs.append(subprocess.Popen(cmd,env=dict(os.environ,P08_LOCAL_PARENT=str(os.getpid()))))
            finally:codes=[p.wait() for p in procs]
            check(codes==[0]*4,'control process failed')
            times=[read(out/(job+'-clock.json')) for job in tags]
            dirs=[out/f'{job}-{s}' for job,s in zip(tags,SEEDS)]
        else:
            check(kind in ('shared','eager','update'),'unsupported implementation')
            with v3_validate.mode(physics),v3_many.enabled(update_graph=kind!='eager',rollout_graph=kind=='shared'):
                times=[fast_probe.sample(out,revision(),'vector',tag,SEEDS)]
            dirs=[out/f'{tag}-{s}' for s in SEEDS]
        wall=time.perf_counter()-begin
        # Common steady interval independent of fast_probe's own timers.
        def elapsed(path):
            entries=[json.loads(v)for v in (path/'progress.jsonl').read_text().splitlines()]
            return entries[-1]['elapsed_s']-entries[0]['elapsed_s']
        report=dict(outer_seconds=wall,training_seconds=max(t['wall_s']for t in times),
                    steady_seconds=max(map(elapsed,dirs)),samples=times)
        if kind!='processes':report['graphs']=read(dirs[0]/'v3.json')
        paths[tag]=dirs
        check([r['seed']for t in times for r in t['rows']]==list(SEEDS),'order')
        results[tag]=report
        put(out/'timings.json',results)
        print(tag,wall,report['training_seconds'],report['steady_seconds'],flush=True)
    ref=paths['fixed-processes'];tests={}
    for k,d in paths.items():
        if k=='fixed-processes':continue
        tests[k]=[checkpoint_match(x,y) for x,y in zip(ref,d)]
    gains={}
    for k in results:
        if k=='fixed-shared':continue
        gains[k]={f:results[k][f]/results['fixed-shared'][f] for f in ('training_seconds','steady_seconds','outer_seconds')}
    return dict(seeds=SEEDS,updates_per_actor=8,optimizer_steps_per_actor=256,train=results,tests=tests,
                gains_of_fixed_shared_over=gains,scope='Same four seeds and action budgets. Stock is a noisy speed reference. Checkpoint equality compares the same ordered solver. No production measurements.')
