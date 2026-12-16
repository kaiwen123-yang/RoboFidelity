"""Two production-style processes vs one two-policy process. Equal per-policy budget."""
from pathlib import Path
import json,os,subprocess as sp,sys,time
from p07.common import check,now,put,read,revision
def child(jobdir,tag,seed):
    from p08.fast_probe import sample
    out=Path(jobdir)
    check(os.environ.get('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0','lease required')
    r=sample(out,revision(),'base',tag,[int(seed)])
    put(out/(tag+'-clock.json'),r)
def run(out,seeds,local_boot=None):
    from p08.fast_probe import sample
    rows=[];batches=[]
    check(len(seeds)==2,'pair')
    for i,mode in enumerate(('parallel','vector','parallel')):
        key=f'pair-{i}'
        put(out/'live.json',dict(at=now(),phase=key,mode=mode))
        t=time.monotonic()
        if mode=='parallel':
            procs=[];tags=[]
            try:
                for seed in seeds:
                    tag=f'{key}-{seed}'
                    tags.append(tag)
                    pre=[sys.executable,'-B','-u']
                    pre+=['-m','p08.fast_parallel'] if local_boot is None else [str(local_boot)]
                    procs.append(sp.Popen([*pre,str(out),tag,str(seed)]))
            finally:
                codes=[p.wait() for p in procs]
            check(codes==[0,0],'two independent baselines')
            parts=[read(out/(tag+'-clock.json'))for tag in tags]
        else:
            rev=revision()
            parts=[sample(out,rev,mode,key,seeds)]
        durations={k:max(r[k]for r in parts) for k in ('steady_s','wall_s')}
        batches.append(dict(mode=mode,elapsed_including_processes=time.monotonic()-t,**durations))
        rows.extend(parts);put(out/'runs.json',rows);put(out/'paired.json',batches)
        print(now(),batches[-1],flush=True)
    return rows,batches
def estimate(b):
    check([x['mode']for x in b]==['parallel','vector','parallel'],'order')
    result={}
    for metric in ('wall_s','steady_s'):
        t=[x[metric]for x in b]
        result[metric]=dict(native=[t[0],t[2]],vector=t[1],min_ratio=min(t[0],t[2])/t[1],mean_ratio=(t[0]+t[2])/(2*t[1]))
    result['pass']=bool(result['steady_s']['min_ratio']>=1.05 and result['steady_s']['mean_ratio']>=1.10
        and result['wall_s']['mean_ratio']>=1.05)
    return result
if __name__=='__main__':child(*sys.argv[1:])
