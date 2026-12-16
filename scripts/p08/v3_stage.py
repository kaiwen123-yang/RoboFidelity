"""One immutable W61 stage. Only the outer controller can issue the next stage."""
import sys,gc,traceback
from p07.common import W,read,put,sha,check,now
from p08.v3_plan import (PLAN,CONFIG,PRELUDE,D,ARMS,LONG,EVALUATIONS,job,case)
from p08.v3_barrier import prior_receipt,check_ticket
from p08.v3_scope import target
from p08.v3_selection import select,short_check,long_compare,terminal_stages

def progress(out,phase,**kw):
    put(out/'live.json',dict(at=now(),phase=phase,**kw))
    print(now(),phase,kw,flush=True)

def eight(out):
    from p02x import gpu
    import torch
    from p08 import v3_validate,v3_mixed,v3_many_test
    check('RTX PRO 6000' in torch.cuda.get_device_name() and gpu.mw.__version__==gpu.mj.__version__=='4.0.0'
          and gpu.wp.__version__=='1.20.0','target stack')
    progress(out,'eight-lane arithmetic')
    put(out/'fixture.json',v3_many_test.test(cuda=True,eight=True))
    checks={'fixture':True}
    for seed in PLAN['eight_physics']:
        gc.collect();torch.cuda.empty_cache()
        progress(out,'eight-lane order reversal',seed=seed)
        r=v3_validate.cross(seed,lanes=8)
        put(out/f'cross-{seed}.json',r)
        checks[str(seed)]=r['exact'] and not any(r['warnings'])
    progress(out,'eight-lane resets')
    gc.collect();torch.cuda.empty_cache()
    r=v3_mixed.run(out/'mixed',eight=True)
    put(out/'mixed.json',r)
    checks['isolation']=r['exact'] and r['distinct']==8
    return dict(status='engineering_pass' if all(checks.values())else 'inspect',checks=checks)

def decision():
    saved=read(D/'selection.json')
    results={s:prior_receipt(s) for s in PRELUDE}
    check(saved['decision']==select(results),'selector input drift')
    return saved['decision']

def execute_training(out,stage,rev):
    from p08.v3_wave import run
    label,_,_,_=case(stage)
    if not stage.startswith('rate-'):
        chosen=decision()['finalists']
        check(chosen and (stage=='reference' or label in chosen),'wrong layout')
    metrics,records=run(out,stage,rev)
    if stage.startswith('rate-'):
        fixed=None
        if label not in ('native','fixed'):
            fixed=prior_receipt('rate-fixed').get('validation',{}).get('seals')
        validation=short_check(label,metrics,records,fixed)
        return dict(status='measured',metrics=metrics,validation=validation)
    check(all(r['updates']==512 and r['steps']==16384 and r['physics']==838860800
              and r['actions']==8388608 for r in records),'long workload')
    if stage=='reference':
        return dict(status='trained',metrics=metrics,records=records)
    control=prior_receipt('reference')
    same=long_compare(records,control['records'])
    return dict(status='trained',metrics=metrics,records=records,comparison=same)

def verify_row(r,src,stage,rev):
    d=W/job(stage)/r['path']
    check(d.resolve()==d and d.is_relative_to(W/job(stage)),'checkpoint path')
    f=d/'update-000512.pt'
    check(r['updates']==512 and sha(f)==r['final_sha'] and src['source']==rev and
          src['status']=='trained','changed checkpoint')
    return f

def panel(out,stage,rev):
    from p02x import gpu
    import torch
    check(gpu.mw.__version__==gpu.mj.__version__=="4.0.0","E12 stack")
    from p07 import panel as evaluator
    from p08 import v3_validate
    from p03.cmd_common import check_job
    _,arm,task=stage.split('-')
    layouts=decision()['finalists']
    control=prior_receipt('reference')
    check(task in LONG['panels'] and arm in ARMS,'unknown panel')
    def row(src):
        r=[r for r in src['records'] if r['arm']==arm and r['seed']==LONG['anchor']]
        check(len(r)==1,'anchor row')
        return r[0]
    a=row(control)
    pa=verify_row(a,control,'reference',rev)
    def weights(f):
        c=torch.load(f,weights_only=True,map_location='cpu')
        check(c['protocol']['P08_treatment']==arm and c['seed']==LONG['anchor']
              and c['source_files']['source']==rev and c['arm']=='keep_avg' and
              c['update']==512,'incorrect evaluation identity')
        return c
    left=weights(pa)
    def assess(label,checkpoint,c):
        progress(out,'E12',arm=arm,panel=task,which=label)
        folder=out/label;folder.mkdir()
        recordings=folder/'recordings';recordings.mkdir()
        meta=dict(checkpoint_arm='keep_avg',checkpoint=sha(checkpoint),seed=c['seed'],source=rev,
                  train_source=c['source_files'],schedule_sha256=c['schedule_sha256'],
                  initial_sha256=c['initial_sha256'],updates=0,arm=arm,panel=task)
        with v3_validate.mode('fixed'):
            raw=evaluator.ref.simulate('keep_avg',task,check_job('track',7321),checkpoint,recordings,meta)
        check(raw['ok'] and raw['requested']==384 and raw['new_native_steps']==23040000 and
              raw['native_sha']==sha(recordings/'native500.npz') and
              raw['metrics']['artifact_sha256']==sha(recordings/'commands.npz'),'E12 clock or artifact')
        put(folder/'raw.json',raw)
        summary=evaluator.locked_score(recordings,folder/'score')
        put(folder/'summary.json',summary)
        gc.collect();torch.cuda.empty_cache()
        return dict(strict=summary['stops']['exchange_joint'],stops=summary['stops'],
                    all384=summary['all384'],matrix=raw['metrics']['matrix_sha256'])
    scores={'reference':assess('reference',pa,left)}
    actors={'reference':left['actor']}
    bindings={'reference':{'actor_source':'reference','checkpoint':a['final_sha']}}
    for label in layouts:
        winner=prior_receipt('long-'+label)
        if winner['status']!='trained':continue
        b=row(winner)
        pb=verify_row(b,winner,'long-'+label,rev)
        right=weights(pb)
        same=[key for key,model in actors.items()if set(model)==set(right['actor']) and
              all(t.dtype==right['actor'][key2].dtype and torch.equal(t,right['actor'][key2])
                  for key2,t in model.items())]
        check(('reference' in same)==winner['comparison']['comparisons'][arm]['actor_equal'],
              'actor record conflict')
        if not same:
            scores[label]=assess(label,pb,right)
            actors[label]=right['actor']
            check(scores[label]['matrix']==scores['reference']['matrix'],'matrix changed')
        bindings[label]=dict(actor_source=same[0]if same else label,checkpoint=b['final_sha'])
    return dict(status='scored',arm=arm,panel=task,seed=LONG['anchor'],scores=scores,bindings=bindings,
                executions=len(scores),solver='fixed',engineering_only=True)

def summary(out,rev):
    stages=read(D/'terminal_plan.json')['stages']
    selected=decision()
    expected=terminal_stages(selected,{s:prior_receipt(s) for s in stages})
    check(stages==expected,'unaccounted study job')
    receipts={};results={};failures={}
    for stage in stages:
        r,ev=check_ticket(stage,rev,True)
        receipts[stage]=ev;results[stage]=r
        if r['status'] in ('technical_error','inspect'):failures[stage]=r.get('checks',r.get('error'))
    put(out/'receipts.json',receipts);put(out/'selection.json',selected)
    table=['stage,processes,lanes,policies,worlds,actions,steady_decisions_s,inclusive_decisions_s,peak_mib,mean_cpu,clean']
    for stage,r in results.items():
        if 'metrics' in r:
            m=r['metrics']
            table.append(','.join([stage]+[str(m[x]) for x in ('workers','lanes','policies','worlds','actions',
                               'steady_rate','inclusive_rate','peak_mib','mean_cpu','clean')]))
    (out/'throughput.csv').write_text('\n'.join(table)+'\n')
    long={k:results['long-'+k] for k in selected['finalists'] if 'long-'+k in results}
    panels={s:r for s,r in results.items() if s in EVALUATIONS}
    put(out/'evaluations.json',panels)
    if long:put(out/'long.json',long)
    for k,r in long.items():
        if not r.get('comparison',{}).get('exact'):failures['match-'+k]='absent or divergent'
    if not selected['baseline_valid']:failures['native']='unusable'
    if selected['excluded']:failures['layouts']=selected['excluded']
    if not long or len(panels)!=12:failures['panels']='incomplete'
    for stage,r in results.items():
        if stage=='reference' or stage.startswith('long-'):
            m=r.get('metrics',{})
            if not m.get('clean') or any(m.get('events',{}).get(k) for k in ('warn_solver','warn_other')):
                failures[stage]='non-isolated, incomplete or solver warning'
    eligible=[k for k,r in long.items() if r.get('comparison',{}).get('exact')
              and 'long-'+k not in failures and 'reference' not in failures]
    choice=max(eligible,key=lambda k:long[k]['metrics']['steady_rate'],default=None)
    if not choice:failures['recommendation']='no validated sustained result'
    return dict(status='inspect' if failures else 'complete',issues=failures,selected=choice,
                short_leader=selected['selected'],short_gain=selected['relative_to_six_native'],
                long_rates={k:r.get('metrics',{}).get('steady_rate')for k,r in long.items()},
                long_exact={k:r.get('comparison',{}).get('exact')for k,r in long.items()},
                scored=sum(r['status']=='scored' for r in panels.values()),verified=len(receipts))

def main(stage):
    with target(stage=stage) as rev:
        ident=job(stage);out=W/ident
        out.mkdir()
        start=now()
        try:
            if stage=='eight':r=eight(out)
            elif stage=='summary':r=summary(out,rev)
            elif stage in EVALUATIONS:r=panel(out,stage,rev)
            else:r=execute_training(out,stage,rev)
        except Exception:
            msg=traceback.format_exc();print(msg,flush=True)
            r=dict(status='technical_error',error=msg)
        files={p.relative_to(out).as_posix():sha(p)for p in out.rglob('*') if p.is_file()}
        put(out/'result.json',dict(r,id=ident,source=rev,stage=stage,protocol=sha(CONFIG),
            barrier=sha(D/'predecessors.json'),production=False,positions=0,automatic_switch=False,
            started=start,at=now(),files=files))
        print(now(),stage,r['status'],flush=True)

if __name__=='__main__':main(sys.argv[1])
