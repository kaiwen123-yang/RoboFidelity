"""One passive tmux observer and post-P08 launcher. No timers on workers.
Run from the new frozen checkout, CODEX_HOOK=0, PYTHONPATH=scripts:src.
Use --check for a read-only preflight. Never submit duplicate identities.
"""
import fcntl,json,os,shutil,subprocess as sp,sys,time,traceback
from pathlib import Path
from p07.common import W,ROOT,BASE,POOL,read,check,put,now,sha
from p08.v3_plan import (CONFIG,PLAN,PRELUDE,D,EVALUATIONS,ALL,PRIOR,LINES,
                         job,task,validate)
from p08.v3_barrier import old_snapshot,frozen,verify_barrier,check_ticket,verify_publication,PUB
from p08.v3_selection import select,terminal_stages
from p08.v3_wave import gpu_owners

LOCK=POOL.parent/'p08-v3-after.lock'

def emit(phase,**kw):
    data=dict(at=now(),phase=phase,deadline=None,kill_on_conversation_end=False,**kw)
    put(D/'latest.json',data)
    print(json.dumps(data),flush=True)

def holds():
    return any(os.path.lexists(f) for f in (D/'HOLD',POOL.parent/'P08-HOLD'))

def preflight(deep=False):
    rev=frozen();protocol=validate()
    check(D.resolve()==D and not os.getenv('P08_LOCAL_PARENT'),'controller scope')
    if deep:
        from p08.v2_closed import SHA
        from p08.v3_lab import SEED2
        for seed,hashes in ((8011,SHA),(8012,SEED2)):
            for arm,h in hashes.items():
                path=BASE/('MCP-RL-p04-'+LINES['learn']['source'][:12])/'work/p04'/f'P04-dev-P8-fit-{arm}-{seed}'/'update-000512.pt'
                check(sha(path)==h,'missing original checkpoint '+str(path))
    old=old_snapshot(deep)
    n=len(old.pop('verified'))
    known=[]
    for s in ALL:
        k=job(s)
        f=POOL/(k+'.json')
        paths=list(BASE.glob('MCP-RL-p04-*/work/p04/'+k+'.issued'))
        if f.exists() or paths or (W/k).exists():
            check((D/'intents'/(s+'.json')).is_file() and len(paths)==1 and paths[0]==W/(k+'.issued')
                  and paths[0].read_text().strip()==rev,'other or ambiguous issue '+k)
            if f.exists():check(read(f)['runtime']==str(ROOT),'different runtime '+k)
            known.append(s)
    return dict(source=rev,protocol=protocol,previous=old,known=known,verified=n,
                held=holds(),new_gpu_reserved=False)

def seal_old(rev):
    if (D/'sealed.json').exists():
        verify_barrier(rev)
        return
    while True:
        old=old_snapshot()
        if old['ready'] and not holds():
            full=old_snapshot(True)
            if full['ready']:
                f=D/'predecessors.json'
                put(f,dict(full,source=rev,protocol=sha(CONFIG)))
                put(D/'sealed.json',dict(source=rev,sha256=sha(f)))
                verify_barrier(rev)
                emit('previous_verified',jobs=665,previous_technical=len(PRIOR),final=True)
                return
        emit('waiting_for_P08',done=old['done'],delivered=old['delivered'],final=old['final'],
            previous_technical=old['prior'],queues=old['queues'],held=holds(),issued=False,gpu_reserved=False)
        time.sleep(45)

def wait_clear(stage):
    while True:
        disk=shutil.disk_usage(W)
        held=holds()
        other=[]
        for p in POOL.glob('*.json'):
            a=read(p)
            if a['state'] in ('waiting','running') and (a.get('demand')or{}).get('gpu_mib'):
                if Path('/proc',str(a['owner_pid'])).is_dir():other.append(p.stem)
        pids=gpu_owners() if stage!='summary' else []
        free=None
        if stage!='summary':
            free=int(sp.check_output(['nvidia-smi','--query-gpu=memory.free',
                    '--format=csv,noheader,nounits'],text=True).strip())
        lack=free is not None and free<task(stage)[1][2]+PLAN['safety']['gpu_free_reserve_mib']
        if not held and not pids and not other and not lack and disk.free/2**30>=PLAN['safety']['disk_min_gib']:
            return
        emit('waiting_for_resources',stage=stage,other=other,pids=pids,free_mib=free,
             held=held,free_disk_gib=round(disk.free/2**30,2))
        time.sleep(30)

def ensure(stage,rev):
    k,cost,args=task(stage)
    ticket=POOL/(k+'.json')
    intent=D/'intents'/(stage+'.json')
    if not intent.exists():
        wait_clear(stage)
        check(frozen()==rev,'revision changed')
        verify_barrier(rev)
        check(not ticket.exists() and not (W/k).exists() and
              not list(BASE.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'previous issue '+k)
        with intent.open('x') as f:
            json.dump(dict(at=now(),source=rev,id=k,stage=stage,cost=cost,command=args),f)
            f.flush();os.fsync(f.fileno())
        env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0',PYTHONDONTWRITEBYTECODE='1')
        if cost[2]==0:env['CUDA_VISIBLE_DEVICES']=''
        cmd=['bash','scripts/p04/launch.sh',k,*map(str,cost),*args]
        proc=sp.Popen(cmd,cwd=ROOT,env=env)
        emit('submitted',stage=stage,job=k,owner=proc.pid)
    else:
        saved=read(intent)
        check(saved['source']==rev and saved['command']==args and saved['id']==k and ticket.exists(),
              'ambiguous launch, do not retry '+k)
        proc=None
    while True:
        rc=proc.poll()if proc else None
        if ticket.exists():
            info=read(ticket)
            check(info['job']==k and info['runtime']==str(ROOT),'wrong W61 owner')
            if info['state']=='ended':break
            check(Path('/proc',str(info['owner_pid'])).is_dir(),'orphaned lease '+k)
        else:info={'state':'registering'}
        if rc is not None:
            check(rc==0 and ticket.exists() and read(ticket)['state']=='ended','launcher failed '+k)
            break
        live=W/k/'live.json'
        emit('working',stage=stage,job=k,state=info['state'],pid=info.get('pid'),
              detail=read(live) if live.is_file() else {})
        time.sleep(10)
    if proc:check(proc.wait()==0,'W61 error '+k)
    result,ev=check_ticket(stage,rev)
    receipt=D/'accepted'/(stage+'.json')
    binding=dict(id=k,source=rev,lease=ev['lease'],result=ev['result'],status=result['status'])
    if receipt.exists():check(read(receipt)==binding,'accepted receipt changed')
    else:put(receipt,binding)
    emit('computed',stage=stage,job=k,status=result['status'])
    return result

def await_delivery(stages,rev):
    todo=set(stages);proofs={}
    while todo:
        for s in sorted(todo):
            k=job(s)
            if (PUB/'complete'/(k+'.json')).is_file():
                bound=read(D/'accepted'/(s+'.json'))
                check(bound['lease']==sha(POOL/(k+'.json')) and bound['result']==sha(W/k/'result.json'),
                      'publication drift')
                proofs[s]=verify_publication(k,rev,bound['lease'])
                todo.remove(s)
        if todo:
            publisher=read(PUB/'delivery.json')
            emit('waiting_for_release',remaining=sorted(todo),verified=len(proofs),
                issues={job(s):publisher['issues'][job(s)]for s in todo if job(s) in publisher['issues']})
            time.sleep(20)
    return proofs

def study(rev):
    seal_old(rev)
    results={};stages=[]
    def run(s):
        stages.append(s)
        results[s]=ensure(s,rev)
        return results[s]
    for stage in PRELUDE:run(stage)
    decision=select(results)
    f=D/'selection.json'
    if f.exists():check(read(f)['decision']==decision,'ranking changed')
    else:put(f,dict(source=rev,at=now(),decision=decision))
    choice=decision['selected']
    emit('ranked',choice=choice,eligible=decision['eligible_order'],excluded=decision['excluded'])
    if choice and run('reference')['status']=='trained':
        for label in decision['finalists']:run('long-'+label)
        if any(results['long-'+k]['status']=='trained' for k in decision['finalists']):
            for stage in EVALUATIONS:run(stage)
    check(stages==terminal_stages(decision,results),'missing results')
    plan=dict(source=rev,stages=stages.copy(),selection=choice,finalists=decision['finalists'])
    put(D/'terminal_plan.json',plan)
    releases=await_delivery(stages,rev)
    summary=run('summary')
    releases.update(await_delivery(['summary'],rev))
    put(D/'complete.json',dict(source=rev,at=now(),production=False,stages=stages,
                               releases=releases,summary=summary))
    emit('finished',status=summary['status'],jobs=len(stages),short_choice=choice,choice=summary.get('selected'),verified=len(releases))

def main():
    check(sys.argv[1:] in ([],['--check']),'arguments')
    if sys.argv[1:]:
        print(json.dumps(preflight(True)));return
    check(os.getenv('TMUX') and os.getenv('CUDA_VISIBLE_DEVICES','0') not in ('','-1') and D.resolve()==D,
          'tmux and visible device required')
    with LOCK.open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        first=preflight()
        if (D/'complete.json').exists():
            print('completed',read(D/'complete.json')['at']);return
        D.mkdir(exist_ok=True)
        for leaf in ('accepted','intents'):(D/leaf).mkdir(exist_ok=True)
        f=D/'launch.json'
        if not f.exists():
            put(f,dict(source=first['source'],protocol=first['protocol'],at=now(),pid=os.getpid(),
                       tmux='p08-v3-after',original=first['previous'],deadline=None,kill_on_conversation_end=False))
        check(read(f)['source']==first['source'] and read(f)['protocol']==first['protocol'],'owner drift')
        try:study(first['source'])
        except BaseException:
            emit('stopped_on_error',reason=traceback.format_exc())
            raise

if __name__=='__main__':main()
