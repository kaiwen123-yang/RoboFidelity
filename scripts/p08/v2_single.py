"""Compare production-style concurrent, independent 512-world learners.
ABBA, two fixed seeds, 8 full PPO updates/arm. Only capture loss and backward.
"""
from pathlib import Path
import os,sys,time,subprocess as sp
from p07.common import check,now,put,read,revision
from p08.fast_rules import compare

def child(folder,tag,seed,mode):
    from p08.fast_probe import sample
    check(os.environ.get('W61_SLOTS') and os.getenv('CODEX_HOOK')=='0' and
          mode in ('base','update_graph'),'mode or admission')
    out=Path(folder)
    r=sample(out,revision(),mode,tag,[int(seed)])
    put(out/(tag+'-clock.json'),r)

def run(out,seeds,*,local_boot=None):
    out=Path(out);out.mkdir(parents=True)
    check(len(set(seeds))==len(seeds)==2,'two independent seeds')
    clocks=[];rows=[]
    for i,mode in enumerate(('base','update_graph','update_graph','base')):
        put(out/'live.json',dict(at=now(),phase=i,mode=mode))
        procs=[];tags=[]
        start=time.monotonic()
        try:
            for seed in seeds:
                tag=f'trial-{i}-{seed}'
                tags.append(tag)
                cmd=[sys.executable,'-B','-u']
                cmd+=['-m','p08.v2_single'] if local_boot is None else [str(local_boot)]
                procs.append(sp.Popen([*cmd,str(out),tag,str(seed),mode]))
        finally:codes=[p.wait() for p in procs]
        check(codes==[0,0],'child exits '+str(codes))
        parts=[read(out/(tag+'-clock.json')) for tag in tags]
        check([r['seeds'] for r in parts]==[[s]for s in seeds] and all(r['mode']==mode for r in parts),'identity')
        clocks.append(dict(mode=mode,elapsed_including_processes=time.monotonic()-start,
                            **{k:max(r[k] for r in parts)for k in ('steady_s','wall_s')}))
        rows.append(parts)
        put(out/'runs.json',rows);put(out/'paired.json',clocks)
        print(now(),i,clocks[-1],flush=True)
    by_arm=[compare(rows[0]+[dict(x,mode='graph')for x in arm]+rows[3],'graph')for arm in rows[1:3]]
    ratios={}
    for k in ('steady_s','wall_s','elapsed_including_processes'):
        values=[c[k]for c in clocks]
        ratios[k]=dict(paired=[values[0]/values[1],values[3]/values[2]],
                       ratio=(values[0]+values[3])/(values[1]+values[2]))
    speed=(min(ratios['steady_s']['paired'])>=1.05 and ratios['steady_s']['ratio']>=1.10
           and ratios['wall_s']['ratio']>=1.05 and ratios['elapsed_including_processes']['ratio']>1.)
    check_train=all(r['training_ok']for r in by_arm)
    result=dict(training_ok=check_train,speed_ok=speed,passed=check_train and speed,
                ratios=ratios,comparisons=by_arm)
    put(out/'comparison.json',result)
    return result
if __name__=='__main__':child(*sys.argv[1:])
