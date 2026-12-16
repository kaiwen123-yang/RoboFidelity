"""One-shot W61 trial and idle-controller handoff. No control over worker PIDs."""
from pathlib import Path
import ctypes,fcntl,json,os,sys,signal,time,traceback,subprocess as sp,shlex,platform,datetime
from p08.queue import BASE,ROOT,W,J,POOL,read,put,sha,now,check
from p08.fast_lease import OLD,REV,PLAN_SHA
from p08.fast_manager import owns_lock
from p08.fast_rules import evaluate

Q=OLD/'work/p04/P08-learn'
HOLD=Q/'HOLD'
D=W/'P08-speed'
APP=D/'approval.json'
CFG=ROOT/'experiments/terrain_memory/p08/accel.json'
JOB='P04-dev-P8-speed-check-01'
TICKET=J/(JOB+'.json')
M=ROOT/'scripts/p08/fast_manager.py'
PY=OLD/'work/envs/d57/bin/python'
TM='p08-learn'
IDENTITY=['work/envs/d57/bin/python','-B','-u','-m','p08.queue','learn']

def emit(phase,**kw):
    data=dict(at=now(),phase=phase,**kw)
    put(D/'latest.json',data)
    print(json.dumps(data),flush=True)
def proc(pid):return Path('/proc',str(pid))
def readcmd(pid):return (proc(pid)/'cmdline').read_bytes().decode().strip('\0').split('\0')
def pid():
    result=sp.run(['tmux','list-panes','-t','='+TM,'-F','#{pane_pid}'],capture_output=True,text=True)
    return int(result.stdout.strip())if result.returncode==0 else None
def identity(p):
    check(p and readcmd(p)==IDENTITY and (proc(p)/'cwd').resolve()==OLD and owns_lock(p),'not original learn dispatcher')
    return [p,(proc(p)/'stat').read_text().rsplit(')',1)[1].split()[19]]
def status():
    s=read(Q/'status.json')
    check(s['source']==REV and s['registry']==PLAN_SHA==sha(Q/'plan.json') and not s['issues'],'old manager state')
    return s
def pending(s,keys):return [k for k in keys if s['tasks'][k]['stage']=='new']
def ready(s,first,later):
    return (len(first)==16 and all(s['tasks'][k]['stage']=='done' for k in first)
            and not s['active'] and len(pending(s,later))==len(later)==128 and s['held'])
def env():
    return dict(os.environ,P04_SHA=REV,W61_POOL=str(POOL),CODEX_HOOK='0',PYTHONPATH=str(OLD/'scripts'),
                PYTHONDONTWRITEBYTECODE='1',GIT_OPTIONAL_LOCKS='0')
def snapshot():
    raw=sp.check_output([str(PY),'-B','-u',str(M),'--check',str(APP)],env=env(),cwd=OLD,text=True)
    return json.loads(raw)
def new_session(fast):
    args=[str(PY),'-B','-u',str(M),str(APP)] if fast else IDENTITY
    log=D/('manager.log' if fast else 'restored.log')
    prefix=['env']+[k+'='+env()[k] for k in ('P04_SHA','CODEX_HOOK','PYTHONPATH','W61_POOL','PYTHONDONTWRITEBYTECODE')]
    shell='exec '+shlex.join(prefix+args)+' >>'+shlex.quote(str(log))+' 2>&1'
    sp.run(['tmux','new-session','-d','-s',TM,'-c',str(OLD),shell],check=True)
def pfd(p):
    check(platform.machine()=='x86_64','expected Linux x86_64')
    return ctypes.CDLL(None,use_errno=True).syscall(434,p,0)
def signal_fd(fd,signal_number):
    check(fd>=0 and ctypes.CDLL(None,use_errno=True).syscall(424,fd,signal_number,None,0)==0,'pidfd')
def lock_free():
    with (POOL/'p08-learn.lock').open('a')as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True
def transfer(owner,first,later,hold_ok):
    report=snapshot()
    check(report['ready'] and report['hold'] and not report['disabled'] and not report['prior_handoff'],'manager preflight')
    old=owner[0];fd=pfd(old)
    check(fd>=0,'pidfd unavailable')
    stopped=False
    try:
        signal_fd(fd,0)
        check(identity(pid())==owner and ready(status(),first,later) and hold_ok(),'changed ownership')
        check(not (proc(old)/'task'/str(old)/'children').read_text().strip(),'learn children active')
        check(not any((J/(k+'.json')).exists() or (Q.parent/(k+'.issued')).exists() for k in later),'new lease race')
        # This descriptor names the idle, childless poller alone. Never send a process-group signal.
        signal_fd(fd,signal.SIGTERM);stopped=True
        for _ in range(100):
            if pid() is None and lock_free():break
            time.sleep(.1)
        check(pid() is None and lock_free() and hold_ok(),'handoff isolation')
        new_session(True)
        for _ in range(100):
            if (D/'fast_manager_state.json').is_file():break
            if pid() is None:break
            time.sleep(.25)
        view=snapshot()
        check(view['ready'] and view['hold'] and view['owns_lease_lock'] and
              view['manager_pid']==pid() and view['approval_sha256']==sha(APP) and hold_ok(),'replacement confirmation')
        put(D/'switched.json',view)
    except BaseException:
        if stopped:
            (D/'DISABLE').touch()
            for _ in range(100):
                if pid() is None and lock_free():break
                if pid()!=old and pid() and owns_lock(pid()):break
                time.sleep(.1)
            if pid() is None and lock_free():
                new_session(False)
                for _ in range(100):
                    if pid() and owns_lock(pid()):break
                    time.sleep(.2)
                identity(pid())
        raise
    finally:os.close(fd)
def validate_gate(rev):
    ticket=read(TICKET);out=W/JOB
    check(ticket['runtime']==str(ROOT) and ticket['job']==JOB and ticket['state']=='ended'
          and ticket['exit_code']==0 and (W/(JOB+'.issued')).read_text().strip()==rev,'gate lease')
    r=read(out/'result.json')
    check(r['source']==rev and r['id']==JOB,'gate origin')
    if r['mode']=='native':return None
    check(r['status']=='qualified' and r['fixture'] and r['config']==sha(CFG) and
          r['mode']=='vector' and r['mode']in read(CFG)['eligible'],'route')
    for k,h in r['files'].items():
        f=out/k
        check(f.resolve()==f and f.is_relative_to(out) and sha(f)==h,'trial hash')
    tests=read(out/'physics.json')
    check([x['seed']for x in tests]==read(CFG)['target_physics'],'physical test identity')
    runs=read(out/'runs.json')
    check(list(r['rows'][0]['seed'] for r in runs[:2])==read(CFG)['target_seeds'],'PPO trial identity')
    score=evaluate([runs],tests,['vector'])['vector']
    speed=read(out/'concurrent.json')
    check(score['passed'] and speed['pass'] and speed['steady_s']['min_ratio']>=1.05 and
          speed['steady_s']['mean_ratio']>=1.10 and speed['wall_s']['mean_ratio']>=1.05,'speed or validation')
    return dict(job=JOB,sha=sha(out/'result.json'),ticket=sha(TICKET),metrics=speed,
                config=sha(CFG),physical=sha(out/'physics.json'),training=sha(out/'runs.json'))
def new_job(job,rows):
    return rows[job]['phase']==1 and rows[job]['command'][2]=='train'
def approval(rev,rows,proof):
    jobs=[k for k in rows if new_job(k,rows)]
    check(len(jobs)==32,'fit count')
    peers={k:jobs[i^1]for i,k in enumerate(jobs)}
    check(all(k.rsplit('-',1)[1]==peers[k].rsplit('-',1)[1]for k in jobs),'same seed')
    return dict(base_rev=REV,backend_rev=rev,gate=proof,mode='vector',peers=peers,allowed_jobs=jobs)
def preflight():
    rev=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
    check(ROOT==BASE/('MCP-RL-p04-'+rev[:12]) and Path.cwd()==ROOT and os.getenv('CODEX_HOOK')=='0','operator')
    check(sp.check_output(['git','-C',str(OLD),'rev-parse','HEAD'],text=True).strip()==REV,'base')
    for root in (ROOT,OLD):
        check(not sp.check_output(['git','-C',str(root),'status','--porcelain','--untracked-files=no']),'changed source')
    cfg=read(CFG)
    check(cfg['eligible']==['vector'] and cfg['base_rev']==REV,'local qualification')
    for name in cfg['pinned']:check(sha(OLD/name)==sha(ROOT/name),'baseline mismatch '+name)
    for name,value in cfg['tested_files'].items():check(sha(ROOT/name)==value,'local hash '+name)
    owner=identity(pid())
    p=pfd(owner[0]);signal_fd(p,0);os.close(p)
    s=status();rows=read(Q/'plan.json')['rows']
    check(len(rows)==144 and len(s['tasks'])==144 and not HOLD.exists(),'stage or prior hold')
    first=[k for k,v in rows.items()if v['phase']==0]
    later=[k for k,v in rows.items()if v['phase']==1]
    check(len(pending(s,later))==128 and not TICKET.exists() and not (W/(JOB+'.issued')).exists(),'already executed')
    approval(rev,rows,{})
    return rev,owner,rows,first,later
def main():
    check(os.getenv('TMUX'),'tmux required')
    D.mkdir(exist_ok=True)
    lock=(POOL/'p08-fast-switch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    rev,owner,rows,first,later=preflight()
    cfg=read(CFG)
    active=[]
    for name in cfg['protect_jobs']:
        t=J/(name+'.json')
        data=read(t)
        check(data['job']==name and data['state']in ('running','ended') and data['demand']['gpu_mib']>0
              and data['started']<=cfg['protect_at'],'protected ticket identity')
        active.append(t.name)
    check(len(set(active))==6,'missing incumbent')
    put(D/'protect.json',dict(at=now(),tickets=active,owner=owner,rev=rev,plan=sha(CFG)))
    hold_id=None;marker=('P08-acceleration '+rev+'\n').encode();trial=None;proof=None
    def ours():
        try:return HOLD.lstat().st_ino==hold_id and HOLD.resolve()==HOLD and HOLD.read_bytes()==marker
        except FileNotFoundError:return False
    try:
        while True:
            s=status()
            if (D/'DISABLE').exists() or s.get('finished') or len(pending(s,later))<128:
                emit('native',reason='opt-out or already issued');return
            if hold_id is None and HOLD.exists():emit('native',reason='external hold');return
            if hold_id is not None:check(ours(),'marker replaced')
            if (POOL/'P08-HOLD').exists() or s.get('free_gib',0)<70:
                emit('native',reason='existing resource hold');return
            protected=[k for k in active if read(J/k)['state']!='ended']
            if not protected and trial is None:
                check(not TICKET.exists() and not (W/(JOB+'.issued')).exists(),'existing gate')
                trial=sp.Popen(['bash','scripts/p04/launch.sh',JOB,'2','8','9000','1','p08.fast_gate'],
                              env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0'),cwd=ROOT)
                emit('qualifying',owner=trial.pid)
            if trial is not None and trial.poll() is not None and proof is None:
                check(trial.returncode==0,'qualification failed')
                proof=validate_gate(rev)
                if proof is None:
                    emit('native',reason='no verified speed and numerical pass');return
                check(not APP.exists(),'previous approval')
                put(APP,approval(rev,rows,proof))
            if not pending(s,first) and hold_id is None:
                if protected:
                    emit('native',reason='protected earlier jobs still active at boundary');return
                with HOLD.open('xb')as f:
                    hold_id=os.fstat(f.fileno()).st_ino;f.write(marker);f.flush();os.fsync(f.fileno())
            if hold_id is not None and ready(s,first,later) and proof:
                transfer(owner,first,later,ours)
                emit('vector',gate=proof,eligible=32,manager=pid());return
            emit('drain' if held_stage(hold_id) else ('verify' if trial else 'protect'),
                 protected=protected,phase0_unissued=len(pending(s,first)),phase0_done=sum(
                     s['tasks'][k]['stage']=='done'for k in first),later_new=len(pending(s,later)),
                 qualified=bool(proof),trial_started=bool(trial),hold=ours())
            time.sleep(5 if not protected else 20)
    except BaseException:
        emit('native',reason=traceback.format_exc())
        raise
    finally:
        if ours():HOLD.unlink()
def held_stage(hold_id):return hold_id is not None
def stop(*args):raise SystemExit
if __name__=='__main__':
    if sys.argv[1:]==['--check']:
        rev,owner,rows,first,later=preflight()
        print(rev,owner,len(first),len(later))
    else:
        for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGHUP):signal.signal(sig,stop)
        main()
