"""One future W61 ticket after all observed incumbent GPU jobs end naturally.
No reservation, dispatch delay, training timeout or queue control while observing.
"""
import fcntl,json,os,signal,subprocess as sp,sys,time
from p08 import v2_switch as switch
from p08.v2_manager import GATE,D,J,PROTOCOL,read,check,sha
from p08.fast_switch import ROOT,OLD,REV,W,Q,POOL,HOLD,identity,pid,status,now,put

def protect():
    # PIDs in container and host can have different numbering. Bind immutable
    # W61 names and registrations, including waiting GPU requests, not PID names.
    items={}
    for p in sorted(J.glob('*.json')):
        t=read(p)
        if t.get('state')=='ended' or not (t.get('demand') or {}).get('gpu_mib'):continue
        check(t['state'] in ('running','waiting','submitted') and t['job']==p.stem and
              p.resolve()==p,'unexpected live ticket')
        items[p.stem]=[t['runtime'],t['registered'],t.get('owner_pid')]
    return items

def pending(items):
    active=[]
    for k,record in items.items():
        t=read(J/(k+'.json'))
        check(t['job']==k and [t['runtime'],t['registered'],t.get('owner_pid')]==record,
              'incumbent changed '+k)
        if t['state']!='ended':active.append(k)
    return active

def check_files():
    from p08.queue import plan as queue_plan
    # Auxiliary queues were added later. Bind this line to the actual
    # original registry and keep the original dispatch module at handoff.
    check(queue_plan('learn')==read(Q/'plan.json')['rows'],'learn registry changed')
    plan=read(PROTOCOL)
    check(plan['base_rev']==REV and plan['eligible']==['vector','graph'] and
          plan['target_physics']==list(range(8201,8207)),'protocol')
    for path,h in plan['tested_files'].items():check(sha(ROOT/path)==h,'pin '+path)
    for path in plan['pinned']:check(sha(ROOT/path)==sha(OLD/path),'base '+path)
    check(not switch.TICKET.exists() and not (W/(GATE+'.issued')).exists()
          and not (W/GATE).exists(),'occupied ticket')
    return sha(PROTOCOL)

def available(state,rows):
    return switch.capacity(state,rows,'graph')

def main(dry):
    rev,owner,rows=switch.preflight()
    digest=check_files()
    if dry:
        s=status()
        print(json.dumps(dict(source=rev,plan=digest,owner=owner,gpu=protect(),
                              eligible=available(s,rows),hold=s['held'])))
        return
    check(os.getenv('TMUX') and os.getenv('CUDA_VISIBLE_DEVICES','0') not in ('','-1')
          and D.resolve()==D,'tmux schedule')
    D.mkdir(exist_ok=True)
    lock=(POOL/'p08-speed2-schedule.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    f=D/'protect.json'
    if not f.exists():
        put(f,dict(at=now(),source=rev,plan=digest,owner=owner,incumbents=protect()))
    scope=read(f)
    check(scope['owner']==owner and scope['source']==rev and scope['plan']==digest,'changed guard')
    while True:
        s=status()
        check(identity(pid())==owner,'original owner changed')
        count=available(s,rows)
        if (count<4 or s.get('finished') or s['held'] or s.get('free_gib',0)<70 or
            any(os.path.lexists(path) for path in (HOLD,POOL/'P08-HOLD',D/'DISABLE'))):
            switch.emit('native',reason='hold, opt-out, disk or too few future fits',remaining=count)
            return
        still=pending(scope['incumbents'])
        if not still:break
        switch.emit('protected_wait',active=still,owner=owner,eligible=count,held=False,
                    gpu_reserved=False,ticket_issued=False)
        time.sleep(45)
    check(check_files()==digest and switch.preflight()[:2]==(rev,owner),'changed deployment')
    switch.emit('w61_qualification',eligible=count,held=False,job=GATE)
    rc=sp.call(['bash','scripts/p04/launch.sh',GATE,'2','10','9000','1','p08.v2_gate'],
               cwd=ROOT,env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0'))
    if rc or not switch.TICKET.exists():
        switch.emit('native',reason='trial failed',code=rc)
        return
    ticket=read(switch.TICKET)
    check(ticket['state']=='ended' and ticket['runtime']==str(ROOT),'missing terminal ticket')
    result=read(W/GATE/'result.json')
    if result['status']!='qualified':
        switch.emit('native',reason=result['status'],checks=result['checks'])
        return
    check(identity(pid())==owner,'manager changed while testing')
    for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,switch.stop)
    switch.main()

if __name__=='__main__':
    check(sys.argv[1:] in ([],['--check']),'arguments')
    main(bool(sys.argv[1:]))
