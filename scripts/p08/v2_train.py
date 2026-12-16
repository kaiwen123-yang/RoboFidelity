"""ABCA or ACBA benchmark. A is two concurrent original workers.
B uses one 1,024-world physical batch; C adds captured PPO updates.
All receive the same initialization, requested commands and step budget.
"""
from pathlib import Path
import gc,json,sys,subprocess as sp,time
from p07.common import check,now,put,read,revision
from p08 import v2_graph,v2_batch
from p08.fast_probe import sample
from p08.fast_parallel import estimate
from p08.fast_rules import compare

def run(out,seeds,*,local_boot=None,reverse=False,use_graph=True):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    check(len(set(seeds))==2 and not (out/'runs.json').exists(),'unique new probe')
    phases=['vector','update_graph']if use_graph else ['vector']
    if reverse:phases.reverse()
    rows={};clocks={}
    for i,mode in enumerate(['base0',*phases,'base1']):
        key=f'pair-{i}'
        put(out/'live.json',dict(at=now(),phase=key,mode=mode))
        t=time.monotonic()
        if mode.startswith('base'):
            procs=[];tags=[]
            try:
                for seed in seeds:
                    tag=f'{key}-{seed}';tags.append(tag)
                    cmd=[sys.executable,'-B','-u']
                    cmd+=['-m','p08.fast_parallel'] if local_boot is None else [str(local_boot)]
                    procs.append(sp.Popen([*cmd,str(out),tag,str(seed)]))
            finally:codes=[p.wait()for p in procs]
            check(codes==[0,0],'baseline exit')
            parts=[read(out/(tag+'-clock.json'))for tag in tags]
        else:
            with v2_batch.enabled(),v2_graph.enabled(mode=='update_graph') as report:
                parts=[sample(out,revision(),'vector',key,seeds)]
            g=report.stats()
            if mode=='update_graph':
                check(g['capture_count']==2 and g['optimizer_steps']==512 and g['replays']==504,'graph count')
                put(out/'graph.json',g)
            del report
            gc.collect()
        clocks[mode]=dict(mode='parallel'if mode.startswith('base')else 'vector',
            elapsed_including_processes=time.monotonic()-t,
            **{k:max(r[k]for r in parts) for k in ('steady_s','wall_s')})
        rows[mode]=parts
        put(out/'runs.json',rows);put(out/'paired.json',clocks)
        print(now(),mode,clocks[mode],flush=True)
    result={}
    for mode in phases:
        comp=compare(rows['base0']+rows[mode]+rows['base1'],'vector')
        comp.pop('speed');comp.pop('speed_ok')
        comp['parallel']=estimate([clocks[k] for k in ('base0',mode,'base1')])
        comp['passed']=comp['training_ok'] and comp['parallel']['pass']
        result[mode]=comp
    if use_graph:
        gain={k:clocks['vector'][k]/clocks['update_graph'][k]for k in ['steady_s','wall_s']}
        result['incremental']=dict(gain,passed=min(gain.values())>=1.05)
    put(out/'comparison.json',result)
    return result
