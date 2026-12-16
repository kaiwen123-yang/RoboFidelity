"""Local CPU-only tests for frozen plans, eligibility, delivery and restart behavior."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import Counter
import copy,sys,os
from p07.common import put,read,sha
from p08 import v3_after as ctl,v3_plan as pl,v3_barrier as bd,v3_selection as sel
from p08.v3_scope import target
from p08 import v3_stage

def reject(f):
    try:f()
    except (ValueError,AssertionError,FileNotFoundError,KeyError):return
    raise AssertionError('expected rejection')

def matrix():
    pl.validate()
    for label in pl.ORDER:
        p,n,_=pl.LAYOUTS[label]
        seq=pl.specs('rate-'+label)
        assert len(seq)*p*n==48 and Counter(z[1]for w in seq for g in w for z in g)==Counter(list(range(8111,8135))*2)
        assert all(len(w)==p and all(len(g)==n for g in w) for w in seq)
    for k in pl.CANDIDATES:
        assert pl.specs('long-'+k)[0][0][:4]==[(a,8013)for a in pl.ARMS]
    assert len(pl.EVALUATIONS)==12
    reject(lambda:target().__enter__())

def fixtures():
    gates={}
    for k,ids in [('gate',range(8351,8357)),('eight',range(8371,8375))]:
        flags=dict.fromkeys(['fixture','isolation',*map(str,ids)],True)
        if k=='gate':flags.update({'8011':True,'8012':True,'exact_updates':True,'faster':True})
        gates[k]=dict(status='engineering_pass',checks=flags)
    fixed=None
    for i,k in enumerate(pl.ORDER):
        stage='rate-'+k;p,n,_=pl.LAYOUTS[k]
        records=[dict(arm=arm,seed=s,updates=8,steps=256,actions=131072,hash='ck'+str(s),
                   state=dict(initial=str(s),schedule=str(s)))for batch in pl.specs(stage) for group in batch for arm,s in group]
        m=dict(policies=48,actions=48*131072,workers=p,lanes=n,waves=48//(p*n),clean=True,
               steady_rate=1000*(i+1),inclusive_rate=1000*(i+1),events=dict(warn_solver=0,warn_other=0))
        r=sel.short_check(k,m,records,fixed)
        assert r['eligible']
        if k=='fixed':fixed=r['seals']
        gates[stage]=dict(status='measured',metrics=m,validation=r)
        if k in pl.CANDIDATES:
            bad=copy.deepcopy(records);bad[-1]['hash']='mismatch'
            assert not sel.short_check(k,m,bad,fixed)['eligible']
            assert not sel.short_check(k,dict(m,clean=False),records,fixed)['eligible']
            reject(lambda:sel.short_check(k,m,records[:-1],fixed))
    return gates

def ranking():
    gates=fixtures()
    assert sel.select(gates)['finalists']==['F','D']
    gates['rate-F']['validation']['eligible']=False
    assert sel.select(gates)['finalists']==['D','E']
    gates['eight']['checks']['8372']=False
    assert sel.select(gates)['finalists']==['D']
    gates['gate']['checks']['faster']=False
    assert sel.select(gates)['finalists']==['D']
    gates['gate']['checks']['8012']=False
    assert sel.select(gates)['finalists']==[]
    gates=fixtures();gates['rate-fixed']['validation']['eligible']=False
    assert sel.select(gates)['finalists']==[]
    ref=[dict(arm=a,seed=8013,hash=a,actor_hash=a,state=dict(initial=a,schedule=a,log=a,
                    states={str(i):{'actor':a}for i in range(9)}))for a in pl.ARMS]
    assert sel.long_compare(ref[::-1],ref)['exact']
    changed=copy.deepcopy(ref);changed[0]['hash']='drift'
    assert not sel.long_compare(changed,ref)['exact']
    reject(lambda:sel.long_compare(ref[:-1],ref))

def controller(fail):
    with TemporaryDirectory() as tmp,ExitStack()as e:
        root=Path(tmp);calls=[]
        db=fixtures()
        def run(s,rev):
            assert rev=='source'
            calls.append(s)
            if s==fail:return dict(status='technical_error')
            if s in db:return db[s]
            return dict(status='trained' if s=='reference' or s.startswith('long-') else 'scored')
        e.enter_context(patch.multiple(ctl,D=root,seal_old=lambda rev:None,ensure=run,emit=lambda *a,**kw:None,
                          await_delivery=lambda stages,rev:{s:[s]for s in stages}))
        ctl.study('source')
        result=read(root/'complete.json')
        assert len(calls)==len(set(calls)) and len(result['releases'])==len(calls)
        assert calls[:10]==pl.PRELUDE and calls[-1]=='summary'
        if fail=='gate':assert len(calls)==11
        elif fail=='eight':assert len(calls)==25 and 'long-F' not in calls
        elif fail=='reference':assert len(calls)==12
        elif fail is None or fail=='long-F':
            assert len(calls)==26 and calls[11:13]==['long-F','long-D']
        else:raise AssertionError(fail)

def previous():
    with TemporaryDirectory() as tmp,ExitStack()as ctx:
        base=Path(tmp)
        q=base/'work/p04/P08-learn';p=base/'pub/complete';p.mkdir(parents=True);q.mkdir(parents=True)
        items={str(i):dict(stage='done',assets=[i])for i in range(665)}
        put(q/'plan.json',dict(rows=items));pin=sha(q/'plan.json')
        s=dict(source='s',registry=pin,tasks=items,issues={},active=[],held=False,delivered=665,finished='now')
        put(q/'status.json',s)
        ctx.enter_context(patch.multiple(bd,root=lambda rev:base,FINAL_ROOT=base,PUB=p.parent,
             LINES={'learn':dict(source='s',registry=pin,jobs=665)},PRIOR=('aux',)))
        assert not bd.old_snapshot()['ready']
        (base/'P08-final').mkdir()
        put(p/(bd.FINAL_JOB+'.json'),{});put(base/'P08-final/complete.json',{})
        assert not bd.old_snapshot()['ready']
        put(p/'aux.json',{})
        assert bd.old_snapshot()['ready']
        put(q/'status.json',dict(s,delivered=664))
        assert not bd.old_snapshot()['ready']
        put(q/'status.json',dict(s,finished=None))
        assert not bd.old_snapshot()['ready']
        put(q/'status.json',dict(s,active=['1']))
        assert not bd.old_snapshot()['ready']
        put(q/'status.json',dict(s,issues={'2':'failed'}))
        assert not bd.old_snapshot()['ready']
        put(q/'status.json',dict(s,registry='drift'))
        reject(bd.old_snapshot)

def positive_scope():
    from p08 import v3_scope as sc
    with TemporaryDirectory() as tmp,ExitStack()as ctx:
        base=Path(tmp);rev='a'*40
        root=base/('MCP-RL-p04-'+rev[:12]);w=root/'work/p04';jobs=base/'jobs'
        w.mkdir(parents=True);jobs.mkdir()
        ctx.enter_context(patch.dict(os.environ,dict(W61_SLOTS='0,1',CODEX_HOOK='0')))
        ctx.enter_context(patch.multiple(sc,BASE=base,ROOT=root,W=w,POOL=jobs,revision=lambda:rev))
        ctx.enter_context(patch.object(sc.Path,'cwd',return_value=root))
        ctx.enter_context(patch.object(bd,'verify_barrier',return_value=True))
        for s in ['gate','eight','rate-E','long-F','panel-band-straight','summary']:
            k,cost,args=pl.task(s);t=jobs/(k+'.json')
            (w/(k+'.issued')).write_text(rev)
            info=dict(job=k,runtime=str(root),slots=[0,1],state='running',pid=os.getpid(),
                      demand=dict(zip(('cores','ram_gib','gpu_mib','scratch_gib'),cost)),
                      command=['python','-B','-u','-m',*args])
            put(t,info)
            with sc.target(stage=s):sc.require_lab()
            reject(sc.require_lab)
            put(t,dict(info,pid=os.getppid()))
            with sc.target(stage=s,child=True):sc.require_lab()
            reject(lambda:sc.target(stage=s).__enter__())
            put(t,dict(info,state='ended'))

def resume():
    with TemporaryDirectory()as tmp,ExitStack()as ctx:
        d=Path(tmp);j=d/'jobs';j.mkdir();(d/'intents').mkdir();(d/'accepted').mkdir()
        ident,cost,args=pl.task('reference')
        put(d/'intents/reference.json',dict(source='r',command=args,id=ident))
        ctx.enter_context(patch.multiple(ctl,D=d,POOL=j,ROOT=d,emit=lambda *a,**k:None,
             check_ticket=lambda *a:({'status':'trained'},{'lease':'a','result':'b'})))
        run=ctx.enter_context(patch.object(ctl.sp,'Popen',side_effect=AssertionError('must not issue')))
        reject(lambda:ctl.ensure('reference','r'))
        put(j/(ident+'.json'),dict(job=ident,runtime=str(d),state='ended'))
        for _ in range(2):assert ctl.ensure('reference','r')['status']=='trained'
        run.assert_not_called()


def reports():
    gates=fixtures()
    selected=sel.select(gates)
    for s in ['reference','long-D','long-F']:
        gates[s]=dict(status='trained',metrics=dict(gates['rate-A']['metrics']),
                      comparison={'exact':True})
    gates['long-D']['metrics']['steady_rate']=1e5
    for s in pl.EVALUATIONS:gates[s]=dict(status='scored')
    for s,item in gates.items():
        if 'metrics'in item:
            m=item['metrics']
            m.update(worlds=512*m['lanes']*m['workers'],peak_mib=123,mean_cpu=1,mean_gpu_pct=98)
    with TemporaryDirectory()as tmp,ExitStack()as ctx:
        d=Path(tmp)
        put(d/'terminal_plan.json',dict(stages=sel.terminal_stages(selected,gates)))
        ctx.enter_context(patch.multiple(v3_stage,D=d,prior_receipt=lambda k:gates[k],
                      decision=lambda:selected,check_ticket=lambda s,*args:(gates[s],{'assets':[1]})))
        r=v3_stage.summary(d,'r')
        assert r['selected']=='D' and r['short_leader']=='F' and r['status']=='complete'
        assert r['verified']==25 and r['scored']==12 and (d/'throughput.csv').is_file()
        gates['long-D']['comparison']={'exact':False}
        r=v3_stage.summary(d,'r')
        assert r['selected']=='F' and r['status']=='inspect'
        gates['long-F']['metrics']['clean']=False
        assert v3_stage.summary(d,'r')['selected'] is None

def receipt():
    with TemporaryDirectory()as tmp,ExitStack()as ctx:
        d=Path(tmp);j=d/'jobs';j.mkdir()
        ctx.enter_context(patch.multiple(bd,POOL=j,W=d,D=d))
        put(d/'predecessors.json',{'ready':True})
        k,cost,args=pl.task('gate')
        put(j/(k+'.json'),dict(command=['python','-B','-u','-m',*args],deadline=None,kill_on_conversation_end=False,
                 wall_deadline_enabled=False,demand=dict(zip(('cores','ram_gib','gpu_mib','scratch_gib'),cost))))
        f=d/k;f.mkdir()
        put(f/'timing.json',{'ok':True})
        put(f/'result.json',dict(stage='gate',protocol=sha(pl.CONFIG),production=False,automatic_switch=False,
                   positions=0,barrier=sha(d/'predecessors.json'),files={'timing.json':sha(f/'timing.json')}))
        ctx.enter_context(patch.object(bd,'evidence',return_value={'lease':'f'}))
        assert bd.check_ticket('gate','r')[1]['lease']=='f'
        put(f/'timing.json',{'ok':False})
        reject(lambda:bd.check_ticket('gate','r'))

if __name__=='__main__':
    assert not os.getenv('W61_SLOTS') and not sys.flags.optimize
    for f in (matrix,ranking,previous,resume,reports,receipt,positive_scope):
        f();print('PASS',f.__name__)
    for name in (None,'gate','eight','reference','long-F'):
        controller(name);print('PASS roll-through',name)
