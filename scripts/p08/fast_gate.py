"""One D57 W61 qualification job. No scientific row, no choice by training reward."""
from pathlib import Path
import sys,os,subprocess as sp,time,json,traceback,hashlib
from p07.common import ROOT,BASE,W,POOL,revision,sha,read,put,check,now
from p08.fast_rules import evaluate
from p08.fast_lease import OLD,REV
CONFIG=ROOT/'experiments/terrain_memory/p08/accel.json'
JOB='P04-dev-P8-speed-check-01'
def environment():
    gpu=sp.check_output(['nvidia-smi','--query-gpu=name,memory.free,memory.used,utilization.gpu,power.draw','--format=csv,noheader'],text=True).strip()
    active={}
    for t in POOL.glob('P04-dev-P8-*.json'):
        rec=read(t)
        if rec.get('state')=='running' and rec['demand']['gpu_mib']>0:
            active[rec['job']]=rec.get('started')
    return dict(at=now(),gpu=gpu,running=active)
def benchmark(out,rev):
    import torch
    from p02x import gpu
    from p08 import fast_parallel,fast_equiv,fast_vector_test
    config=read(CONFIG)
    check(os.environ.get('W61_SLOTS') and os.environ.get('CODEX_HOOK')=='0' and
        ROOT.name=='MCP-RL-p04-'+rev[:12] and (W/(JOB+'.issued')).read_text().strip()==rev,'W61 gate only')
    # Exact same base training and physics implementations as the later fits.
    for k in config['pinned']:
        check(sha(ROOT/k)==sha(OLD/k),'base drift '+k)
    for k,h in config['tested_files'].items():check(sha(ROOT/k)==h,'local implementation drift '+k)
    check(config['base_rev']==REV and config['eligible'],'local gate')
    check(torch.cuda.is_available() and torch.cuda.device_count()==1,'device')
    env=dict(torch=str(torch.__version__),mujoco=gpu.mj.__version__,warp=gpu.wp.__version__,
             mjwarp=gpu.mw.__version__,device=torch.cuda.get_device_name(0),
             admission=environment(),source=rev,plan=sha(CONFIG))
    put(out/'environment.json',env)
    check('RTX PRO 6000' in env['device'] and env['mujoco']=='4.0.0' and env['mjwarp']=='4.0.0' and
          env['torch'].startswith('2.8.0') and env['warp']=='1.20.0','target stack')
    check(sys.flags.optimize==0,'assertions required')
    # Synthetic dynamics isolate the policy, reset and Adam arithmetic from the contact solver.
    fast_vector_test.test(use_cuda=True,qualification=True)
    put(out/'fixture.json',dict(exact_cuda_optimizer=True,at=now()))
    tests=[]
    for seed in config['target_physics']:
        put(out/'live.json',dict(phase='physics',seed=seed,at=now()))
        tests.append(fast_equiv.physical(steps=12,seed=seed))
        put(out/'physics.json',tests)
    eligible=[m for m in config['eligible'] if all(x[m]['passed'] for x in tests)]
    scores={}
    if eligible:
        check(eligible==['vector'],'only the locally accepted vector implementation may proceed')
        runs,batches=fast_parallel.run(out,tuple(config['target_seeds']))
        scores=evaluate([runs],tests,eligible)
        measured=fast_parallel.estimate(batches)
        put(out/'concurrent.json',measured)
        scores['vector']['concurrent']=measured
        scores['vector']['passed'] &= measured['pass']
    put(out/'metrics.json',scores)
    winners=[m for m in eligible if scores[m]['passed']]
    mode=max(winners,key=lambda m:scores[m]['comparisons'][0]['speed']['steady_s']['min_ratio'],default='native')
    return dict(status='qualified' if mode!='native' else 'retain_native',mode=mode,
        physics_pass=eligible,summary={m:dict(passed=s['passed'],concurrent=s['concurrent'],
        problems=s['comparisons'][0]['problems'])for m,s in scores.items()},
        additional=environment(),config=sha(CONFIG),fixture=True,scored_scientific_positions=0)
def main():
    rev=revision();out=W/JOB
    check(os.environ.get('W61_SLOTS') and ROOT.name=='MCP-RL-p04-'+rev[:12]
          and (W/(JOB+'.issued')).read_text().strip()==rev,'unregistered')
    out.mkdir()
    try:r=benchmark(out,rev)
    except Exception:
        err=traceback.format_exc();print(err,flush=True)
        r=dict(status='technical_error',mode='native',error=err)
    put(out/'result.json',dict(r,id=JOB,source=rev,at=now(),files={str(p.relative_to(out)):sha(p)
        for p in out.rglob('*')if p.is_file()},production=False))
    print(now(),r['status'],r['mode'],flush=True)
if __name__=='__main__':main()
