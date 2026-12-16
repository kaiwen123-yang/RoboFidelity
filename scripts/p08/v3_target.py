"""Future W61-only qualification entry point. Never switches production.
The source tree must be independently deployed and the work explicitly
admitted by the existing publisher's W61 pool after P08 completion.
"""
import os,sys
from pathlib import Path
if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
    del sys.path[0]
from p08.v3_scope import target,JOB
from p07.common import W,BASE,sha,put,now,check

def trial(directory):
    import torch
    from p02x import gpu
    from p08 import v3_validate,v3_many_test,v3_mixed,v3_bench
    from p08.v2_closed import SHA
    from p08.v3_lab import SEED2
    check('RTX PRO 6000' in torch.cuda.get_device_name() and gpu.mw.__version__=='4.0.0' and
          gpu.mj.__version__=='4.0.0' and gpu.wp.__version__=='1.20.0','target stack')
    put(directory/'environment.json',dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
        warp=gpu.wp.__version__,mjwarp=gpu.mw.__version__,xml=sha(gpu.XML)))
    put(directory/'fixture.json',v3_many_test.test(cuda=True))
    checks={'fixture':True}
    for seed in range(8351,8357):
        r=v3_validate.cross(seed)
        put(directory/f'cross-{seed}.json',r)
        put(directory/'live.json',dict(at=now(),phase='cross',seed=seed))
        checks[str(seed)]=r['exact'] and not any(r['warnings'])
    root=BASE/'MCP-RL-p04-cb4921852235/work/p04'
    for seed,pins in ((8011,SHA),(8012,SEED2)):
        paths={k:root/f'P04-dev-P8-fit-{k}-{seed}'/'update-000512.pt'for k in pins}
        put(directory/'live.json',dict(at=now(),phase='closed',seed=seed))
        r=v3_validate.closed(paths,seed,pins,seed==8012)
        put(directory/f'closed-{seed}.json',r)
        checks[str(seed)]=r['passed'] and r['exact'] and all(
            u['aa']['warning']['a']==0 for u in r['models'].values())
    put(directory/'live.json',dict(at=now(),phase='mixed'))
    mixed=v3_mixed.run(directory/'mixed')
    put(directory/'mixed.json',mixed)
    checks['isolation']=mixed['exact']
    put(directory/'live.json',dict(at=now(),phase='timing'))
    rates=v3_bench.run(directory/'timing',Path(__file__).resolve())
    put(directory/'bench.json',rates)
    checks['exact_updates']=all(t['exact'] for tag in ('fixed-shared','fixed-eager')for t in rates['tests'][tag])
    checks['faster']=all(rates['gains_of_fixed_shared_over'][tag][k]>=1.1
          for tag in ('fixed-processes','stock-processes')for k in ('steady_seconds','training_seconds'))
    return checks

def main():
    from traceback import format_exc
    from p08.v3_plan import CONFIG,D
    child=os.environ.get('P08_LOCAL_PARENT') is not None
    with target(child=child) as rev:
        if child:
            from p02x import gpu
            check(gpu.mw.__version__==gpu.mj.__version__=="4.0.0","child physics stack")
            from p08 import v3_bench
            check(os.environ['P08_LOCAL_PARENT']==str(os.getppid()) and
                  Path(sys.argv[1]).resolve()==W/JOB/'timing','child scope')
            return v3_bench.child(*sys.argv[1:])
        d=W/JOB;d.mkdir()
        try:
            checks=trial(d)
            result=dict(status='engineering_pass' if all(checks.values()) else 'inspect',checks=checks)
        except Exception:
            result=dict(status='technical_error',error=format_exc())
        put(d/'result.json',dict(result,id=JOB,at=now(),source=rev,production=False,positions=0,
            automatic_switch=False,stage='gate',protocol=sha(CONFIG),barrier=sha(D/'predecessors.json'),
            files={p.relative_to(d).as_posix():sha(p)for p in d.rglob('*') if p.is_file()}))

if __name__=='__main__':main()
