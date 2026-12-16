"""Offline-only P08 lab. Single owner, no tmux, scheduler or publication calls.
Run in a local fixture with repo/scripts and its dependency trees as siblings.
No output is recognized as a production result.
"""
import os,sys
from pathlib import Path
if sys.path and Path(sys.path[0]).resolve()==Path(__file__).resolve().parent:
    del sys.path[0]
import argparse,fcntl,json,tempfile
from contextlib import contextmanager

SEED2={'coupled':'6a66fd10112503d75895eeb733990d2ef118bbe676c005e375e862f882c27ed0',
       'peak':'f095538782177053a50d150f54a18afbee84c82d3e0f0b82caf9c2e5ba669327'}
def need(x,reason):
    if not x:raise ValueError(reason)

@contextmanager
def offline():
    import torch
    from p02x import resident
    base=resident.ROOT.parent
    child=os.environ.get('P08_LOCAL_PARENT')
    need(os.getenv('CODEX_HOOK')=='0' and not base.is_relative_to(Path('/root/autodl-tmp'))
         and base.name!='autodl-tmp' and (base/'MCP-RL-p01-runtime').is_dir(),'local fixture only')
    if child:
        need(child==str(os.getppid()) and os.getenv('W61_SLOTS')=='local-dev-5080','child owner')
    else:
        need(not os.getenv('W61_SLOTS'),'do not use in a W61 process')
    with (base/'local-5080.lock').open('a') as lock:
        if not child:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(torch.cuda.is_available() and '5080' in torch.cuda.get_device_name(),'expected local development device')
        torch.set_num_threads(1)
        os.environ['W61_SLOTS']='local-dev-5080'
        resident.OLD=base/'MCP-RL-p01-runtime'
        resident.head=lambda:'local-check-only'
        from p02x import gpu,rigid_train
        from p07 import common
        common.revision=resident.head
        old=gpu.ET.tostring
        def relocate(*args,**kwargs):
            raw=old(*args,**kwargs)
            return raw.replace('/root/autodl-tmp/MCP-RL/work/assets/go2/',
                       str(base/'MCP-RL/work/assets/go2')+'/') if isinstance(raw,str) else raw
        gpu.ET.tostring=relocate
        try:
            need(gpu.mw.__version__==gpu.mj.__version__=='4.0.0' and gpu.wp.__version__=='1.20.0'
                 and rigid_train.qualification()['passed'],'local physics dependencies')
            yield dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                       mjwarp=gpu.mw.__version__,warp=gpu.wp.__version__,xml=common.sha(gpu.XML))
        finally:
            gpu.ET.tostring=old
            if not child:os.environ.pop('W61_SLOTS',None)

def main():
    if os.environ.get('P08_LOCAL_PARENT'):
        with offline():
            from p08.v3_bench import child
            child(*sys.argv[1:])
        return
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test',choices=('ablate','mixed','first','cross','closed','clock','fixture','bench','solver','scale'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--weights',type=Path,help='Root with <seed>/<coupled|peak>.pt for the two full policy pairs')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    def save(name,data):
        with (args.output/(name+'.json')).open('x') as f:
            json.dump(data,f,allow_nan=False,indent=2)
            f.write('\n')
    with offline() as info,tempfile.TemporaryDirectory(prefix='v3-offline-') as scratch:
        from p08 import v3_validate as validate
        save('environment',info)
        tmp=Path(scratch)
        if args.test=='ablate':
            from p08 import v3_ablate
            v3_ablate.historical(save)
            v3_ablate.bounded(save)
        elif args.test=='mixed':
            from p08.v3_mixed import run
            save('mixed',run(tmp/'different-objectives'))
        elif args.test=='first':
            from p08.v3_first import first
            for seed in (8181,8182):
                for name in ('stock','orderonly','unordered','fixed'):
                    save(f'first-{seed}-{name}',first(seed,name))
        elif args.test=='cross':
            for seed in range(8311,8317):save(f'cross-{seed}',validate.cross(seed))
        elif args.test=='closed':
            from p08.v2_closed import SHA
            need(args.weights is not None,'--weights is required for closed')
            for seed,expected in [(8011,SHA),(8012,SEED2)]:
                paths={k:args.weights/str(seed)/(k+'.pt') for k in expected}
                save(f'fixed_{seed}',validate.closed(paths,seed,expected,seed==8012))
        elif args.test=='clock':
            from p08 import v3_clock,v3_profile
            save('ppo',v3_profile.ppo(tmp/'profile'))
            save('clock',v3_clock.run(tmp/'clock'))
            save('policyprof',v3_profile.on_policy(tmp/'kernel'))
        elif args.test=='scale':
            from p08 import v3_profile
            for n in (512,1024,2048,4096):save(f'physics-{n}',v3_profile.physics(n,profile=n in (512,2048)))
        elif args.test=='fixture':
            from p08.v3_many_test import test
            save('cuda_fixture',test(cuda=True))
        elif args.test=='bench':
            from p08 import v3_bench
            save('train_bench',v3_bench.run(tmp/'training',Path(__file__).resolve()))
        elif args.test=='solver':
            from p08 import v3_solver_bench
            for n in (512,2048):save(f'solver_bench_{n}',v3_solver_bench.bench(n))
if __name__=='__main__':main()
