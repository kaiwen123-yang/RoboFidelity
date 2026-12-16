"""Opt in to an already qualified policy backend in the middle of P08.

Run from the NEW immutable D57 checkout: python -B -u -m p08.v2_switch
--gate P04-dev-P8-speed-check-02.  The trial belongs to its own W61 job.
This observer never holds the queue during testing and never signals a worker.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import traceback
from p08 import fast_switch as sw
from p08.v2_manager import APP,D,GATE,J,approval,base,check,gate,inventory,selection,read,sha

MANAGER = sw.ROOT/'scripts/p08/v2_manager.py'
TICKET = J/(GATE+'.json')
LOCK = sw.POOL/'p08-fast-switch.lock'


def emit(phase,**kwargs):
    row=dict(at=sw.now(),phase=phase,**kwargs)
    sw.put(D/'latest.json',row)
    print(json.dumps(row,ensure_ascii=False),flush=True)


def preflight():
    rev=sw.ROOT.name.removeprefix('MCP-RL-p04-')
    check(os.getenv('CODEX_HOOK')=='0' and Path.cwd()==sw.ROOT==sw.ROOT.resolve() and
          sw.ROOT.parent==sw.BASE and len(rev)==12 and D==sw.W/'P08-speed-v2','runtime')
    for root in (sw.ROOT,sw.OLD):
        check(not subprocess.check_output(['git','-C',str(root),'status','--porcelain',
                                            '--untracked-files=no']),'changed source')
    def head(root):
        return subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
    backend=head(sw.ROOT)
    check(backend.startswith(rev) and backend!=sw.REV and head(sw.OLD)==sw.REV,'commits')
    check(not os.path.lexists(sw.HOLD) and not os.path.lexists(APP) and
          not (D/'fast_manager_state.json').exists() and not (D/'DISABLE').exists(),'hold or prior handoff')
    owner=sw.identity(sw.pid())
    fd=sw.pfd(owner[0]);check(fd>=0,'pidfd only')
    try:sw.signal_fd(fd,0)
    finally:os.close(fd)
    state=sw.status()
    rows=read(sw.Q/'plan.json')['rows']
    check(len(rows)==144 and set(state['tasks'])==set(rows) and not state.get('finished')
          and all(state['tasks'][k]['stage']=='done' for k,r in rows.items()if r['phase']==0),
          'phase 0 incomplete')
    return backend,owner,rows


def capacity(state,rows,mode='vector'):
    fresh={k for k,t in state['tasks'].items()if t['stage']=='new'}
    return len(selection(rows,fresh,mode)[0])


def tail(state,rows):
    """Decline a drain while any fit is long or a worker awaits resources.

    With six live fits require a tight group. When some slots have already
    entered assessment allow a wider spread but insist all fits are past
    update 460. No process, lease or epoch is cut short by this rule.
    """
    live={k for k,t in state['tasks'].items()if t['stage'] not in ('new','done')}
    if set(state['active'])!=live:return False,'transition',[]
    steps=[]
    for k in sorted(live):
        if state['tasks'][k]['stage']!='running':return False,'registration or lease wait',steps
        if not base.fit(rows[k]):continue
        f=sw.Q.parent/k/'live.json'
        if not f.is_file():return False,'new fit',steps
        r=read(f)
        check(r['id']==k and r['source']==sw.REV and 1<=r['update']<=512 and
              r['optimizer_steps']==32*r['update'],'fit identity')
        steps.append(r['update'])
    if not steps:return True,'only final evaluation or idle',steps
    if len(steps)==6:
        ok=min(steps)>=410 and max(steps)-min(steps)<=24
    else:
        ok=min(steps)>=460
    return ok,('short tail' if ok else 'training'),steps


def same_boundary(s,done,pending):
    return (s.get('held') and not s['active'] and not s['issues'] and not s.get('finished')
            and len(done)+len(pending)==len(s['tasks'])==144
            and all(s['tasks'][k]['stage']=='done' for k in done)
            and all(s['tasks'][k]['stage']=='new' for k in pending))


def transfer(owner,done,pending,owned):
    # Reuse the v1 pidfd transition. Only readiness and the names of the
    # controller/permit change. PIDs, owner start checks, childless guard,
    # manager lock, restart-on-launch-failure and native fallback stay intact.
    before=sw.D,sw.APP,sw.M,sw.ready
    sw.D,sw.APP,sw.M,sw.ready=D,APP,MANAGER,same_boundary
    try:sw.transfer(owner,done,pending,owned)
    finally:sw.D,sw.APP,sw.M,sw.ready=before


def main():
    check(os.getenv('TMUX'),'tmux only')
    check(D.resolve()==D,'linked operations folder')
    D.mkdir(exist_ok=True)
    lock=LOCK.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rev,owner,rows=preflight()
    marker=('P08-speed-v2 '+rev+' '+str(os.getpid())+'\n').encode()
    inode=None
    pending=None
    proof=None
    def owned():
        try:
            return (inode is not None and sw.HOLD.lstat().st_ino==inode and
                    sw.HOLD.resolve()==sw.HOLD and sw.HOLD.read_bytes()==marker)
        except FileNotFoundError:return False
    try:
        while True:
            s=sw.status()
            # Until the gate selects the mode, even one outstanding fit may
            # be eligible for the single-policy update graph.
            count=capacity(s,rows,proof['mode'] if proof else 'graph')
            if not count or s.get('finished'):
                emit('native',reason='no eligible unissued training');return
            if ((D/'DISABLE').exists() or os.path.lexists(sw.POOL/'P08-HOLD')
                    or (os.path.lexists(sw.HOLD) and not owned()) or s.get('free_gib',0)<70):
                emit('native',reason='external hold, disable, or disk reserve');return
            if proof is None:
                ticket=read(TICKET)if TICKET.exists()else {}
                if ticket.get('state')!='ended':
                    emit('await_gate',gate=ticket.get('state','unissued'),held=False,eligible=count)
                    time.sleep(20);continue
                try:proof=gate(rev)
                except (KeyError,ValueError,OSError,TypeError) as e:
                    emit('native',reason='verification refused',detail=str(e));return
                count=capacity(s,rows,proof['mode'])
                if not count:
                    emit('native',reason='no matches for qualified mode');return
                emit('qualified',mode=proof['mode'],gate=proof['sha'],eligible=count,
                     update_graph=proof['update_graph'])
            check(sw.identity(sw.pid())==owner,'original manager changed')
            if inode is None:
                ok,why,steps=tail(s,rows)
                if not ok:
                    emit('wait_tail',reason=why,active_fit_updates=steps,held=False,eligible=count)
                    time.sleep(12);continue
                # Only after all gate checks, never between matching a
                # pending worker and its .issued/lease record.
                pending=sw.pending(s,rows)
                with sw.HOLD.open('xb') as f:
                    inode=os.fstat(f.fileno()).st_ino
                    f.write(marker);f.flush();os.fsync(f.fileno())
                emit('drain',reason=why,active_fit_updates=steps,eligible=count,held=True)
                time.sleep(2);continue
            check(owned(),'own HOLD replaced')
            if sw.pending(s,rows)!=pending:
                # A native registration was in flight. Keep that assignment,
                # release our flag immediately and wait for another tail.
                sw.HOLD.unlink()
                inode=None
                emit('wait_tail',reason='native dispatch won race',held=False)
                time.sleep(12);continue
            if s.get('held') and not s['active']:
                done,unused,jobs=inventory(rows,s,proof['mode'])
                check(gate(rev)==proof and unused==pending,'changed proof or partition')
                check(owned() and not APP.exists() and not (D/'DISABLE').exists(),'handoff changed')
                with APP.open('x')as f:
                    json.dump(approval(rev,rows,s,proof),f,allow_nan=False)
                    f.flush();os.fsync(f.fileno())
                transfer(owner,list(done),pending,owned)
                emit(proof['mode'],eligible=len(jobs),old_done=len(done),manager=sw.pid(),gate=proof['sha'],
                     update_graph=proof['update_graph'])
                return
            emit('drain',active=s['active'],eligible=count,held=True)
            time.sleep(6)
    except BaseException:
        emit('handoff_exception',detail=traceback.format_exc())
        raise
    finally:
        if owned():sw.HOLD.unlink()


def stop(*args):raise SystemExit


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--gate',required=True,choices=[GATE])
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    if args.check:
        rev,owner,rows=preflight()
        s=sw.status()
        print(json.dumps(dict(source=rev,owner=owner,eligible=capacity(s,rows),graph_eligible=capacity(s,rows,'graph'),
             tail=tail(s,rows),gate=read(TICKET)['state']if TICKET.exists() else 'unissued')))
    else:
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,stop)
        main()
