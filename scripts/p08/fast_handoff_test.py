"""WSL-only private-socket handoff rehearsal. Run from P08 repo with python3 -B."""
import os, subprocess as sp, sys, tempfile, json, time, shutil, hashlib, traceback
from pathlib import Path

REV='cb492185223528d1cd6bb95f3f61f1c129f7e9f2'
SRC=Path.cwd()/'scripts/p08'
SCRIPT=Path(__file__).resolve()
if sys.path and Path(sys.path[0]).resolve()==SCRIPT.parent:
    del sys.path[0]
def dump(p,d):p.write_text(json.dumps(d))
def wait(check):
    for _ in range(200):
        if check():return
        time.sleep(.05)
    raise TimeoutError('condition not reached')

def child(mode):
    from p08 import fast_switch as sw
    from p08 import queue
    # Any real process outside this specimen is ineligible even before the production checks.
    root=Path(os.environ['HANDOFF_TMP'])
    assert root.name.startswith('p08-sandbox-') and root==sw.BASE==sw.OLD.parent==sw.ROOT.parent
    assert str(root/'tmux')==os.environ['TMUX_TMPDIR']
    assert Path(shutil.which('tmux'))==root/'bin/tmux'
    os.chdir(sw.ROOT)
    assert sw.OLD.is_relative_to(root)
    sw.Q.mkdir(parents=True)
    sw.D.mkdir(parents=True)
    sw.J.mkdir(parents=True)
    reg=dict(source=REV,line='learn',rows=queue.plan('learn'),deadline=None,kill_on_conversation_end=False)
    dump(sw.Q/'plan.json',reg)
    assert sw.sha(sw.Q/'plan.json')==sw.PLAN_SHA
    tasks={}
    for k,row in reg['rows'].items():
        if row['phase']==1:
            tasks[k]=dict(stage='new')
            continue
        out=sw.Q.parent/k
        out.mkdir()
        dump(out/'result.json',dict(id=k,source=REV,blocked=False))
        (sw.Q.parent/(k+'.issued')).write_text(REV+'\n')
        t=sw.J/(k+'.json')
        dump(t,dict(job=k,runtime=str(sw.OLD),state='ended',exit_code=0,command=['python','-B','-u','-m',*row['command']]))
        tasks[k]=dict(stage='done',lease=sw.sha(t),result=sw.sha(out/'result.json'),assets=[42])
    dump(sw.Q/'status.json',dict(source=REV,registry=sw.PLAN_SHA,tasks=tasks,active=[],events=[],held=False,issues={},free_gib=400))
    sw.new_session(False)
    wait(lambda: sw.pid() and sw.owns_lock(sw.pid()))
    # Old poller is initially held by our fixture. Verify preflight in the exact frozen state first.
    rev,owner,rows,first,later=sw.preflight()
    assert owner[0]==sw.pid() and owner==sw.identity(sw.pid())
    assert rev==os.environ['HANDOFF_REV']
    assert len(first)==16 and len(later)==128 and len(sw.pending(sw.status(),later))==128
    assert not (sw.proc(owner[0])/'task'/str(owner[0])/'children').read_text().strip()
    dump(sw.APP,sw.approval(rev,rows,dict(scope='fixture-only')))
    sw.HOLD.write_bytes(b'fixture-owned')
    inode=sw.HOLD.stat().st_ino
    def hold_ok():
        return sw.HOLD.stat().st_ino==inode and sw.HOLD.read_bytes()==b'fixture-owned'
    # Poll is every 12 s in production. This rehearsal uses the same implementation
    # with only the sleep interval reduced and the separate global hold removed now.
    (sw.POOL/'P08-HOLD').unlink()
    wait(lambda: sw.ready(sw.status(),first,later))
    pre=sw.snapshot()
    assert pre['ready'] and pre['hold'] and not pre['disabled'] and not pre['prior_handoff']
    original_session=sw.new_session
    if mode=='failure':
        def broken(fast):
            if fast:
                bad=sw.read(sw.APP);bad['base_rev']='0'*40
                dump(sw.APP,bad)
            original_session(fast)
        sw.new_session=broken
    if mode=='stale':
        try: sw.transfer([owner[0],'-1'],first,later,hold_ok)
        except ValueError as exc:assert 'ownership' in str(exc)
        else:raise AssertionError('stale identity accepted')
        assert sw.identity(sw.pid())==owner and sw.owns_lock(sw.pid())
        print(mode,'rejected without signaling the fixture controller')
        return
    error=None
    try: sw.transfer(owner,first,later,hold_ok)
    except Exception as e:
        error=e
        if mode!='failure':raise
    assert sw.pid()!=owner[0]
    assert sw.owns_lock(sw.pid()) and not sw.lock_free() and hold_ok()
    assert sw.ready(sw.status(),first,later)
    if mode=='failure':
        assert error is not None and (sw.D/'DISABLE').exists()
        assert sw.identity(sw.pid())[0]==sw.pid() and not (sw.D/'switched.json').exists()
        assert 'approval revisions or mode' in (sw.D/'manager.log').read_text()
    else:
        assert error is None and not (sw.D/'DISABLE').exists()
        v=sw.snapshot()
        assert v['manager_pid']==sw.pid() and v['owns_lease_lock'] and v['hold'] and v['phase1_fit_new']==32
        assert sw.read(sw.D/'switched.json')['manager_pid']==sw.pid()
    # Release the fixture marker and prove actual dispatch goes to six mock shell calls.
    sw.HOLD.unlink()
    wait(lambda:len(list(root.glob('dispatch-*')))==6)
    wait(lambda:len(sw.status()['active'])==6)
    entries=[x.read_text().strip() for x in root.glob('dispatch-*')]
    assert len(entries)==6 and all(x==('native' if mode=='failure' else 'vector') for x in entries),entries
    assert len(set(sw.status()['active']).intersection(first))==0
    print('PASS',mode,dict(initial=owner[0],current=sw.pid(),slots=len(entries),route=entries[0],lock=sw.owns_lock(sw.pid())))

def init(repo):
    def git(*a):
        return sp.check_output(['/usr/bin/git','-C',str(repo),*a],text=True).strip()
    git('init','-q')
    (repo/'.gitignore').write_text('work/\n__pycache__/\n')
    git('add','.')
    git('-c','user.name=Fixture','-c','user.email=fixture@localhost','commit','-qm','local fixture')
    return git('rev-parse','HEAD')

def test(mode):
    with tempfile.TemporaryDirectory(prefix='p08-sandbox-') as tmp:
        root=Path(tmp).resolve()
        old=root/('MCP-RL-p04-'+REV[:12]);new=root/'candidate'
        tools=root/'bin';tools.mkdir()
        tm=root/'tmux';tm.mkdir(mode=0o700)
        socket=tm/'handoff.sock'
        env=dict(PATH=str(tools)+':/usr/bin:/bin',HOME=str(root),TMUX_TMPDIR=str(tm),TMPDIR=str(root),
                 HANDOFF_TMP=str(root),CODEX_HOOK='0',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                 GIT_CONFIG_NOSYSTEM='1',LANG='C.UTF-8')
        def shell(p,s):
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_text('#!/bin/bash\nset -e\n'+s+'\n');p.chmod(0o700)
        shell(tools/'tmux',f'exec /usr/bin/tmux -f /dev/null -S "{socket}" "$@"')
        shell(tools/'git',f"""if [[ "$1" == '-C' ]]; then cd "$2"; shift 2; fi
[[ $PWD == {root}/* ]] || exit 88
if [[ $PWD == {old} && "$*" == "rev-parse HEAD" ]];then echo '{REV}';else exec /usr/bin/git "$@";fi""")
        for repo in (old,new):
            folder=repo/'scripts/p08'
            folder.mkdir(parents=True)
            for name in ['__init__.py','queue.py','training_plan.py']:
                src=(SRC/name).read_text()
                (folder/name).write_text(src.replace('time.sleep(12)','time.sleep(.25)'))
            shell(repo/'scripts/p04/launch.sh',f'printf "native\\n" > {root}/dispatch-"$1"')
            (repo/'work/envs/d57/bin').mkdir(parents=True)
            (repo/'work/envs/d57/bin/python').symlink_to('/usr/bin/python3')
        for name in ('fast_worker.py','fast_lease.py','fast_manager.py','fast_rules.py','fast_switch.py'):
            src=(SRC/name).read_text()
            (new/'scripts/p08'/name).write_text(src.replace('/root/autodl-tmp',str(root)))
        shell(new/'scripts/p08/fast_launch.sh',f'printf "vector\\n" > {root}/dispatch-"$1"')
        config=new/'experiments/terrain_memory/p08/accel.json'
        config.parent.mkdir(parents=True)
        dump(config,dict(eligible=['vector'],base_rev=REV,pinned=['scripts/p08/queue.py'],tested_files={}))
        init(old)
        rev=init(new)
        final=root/('MCP-RL-p04-'+rev[:12]);new.rename(final)
        pool=root/'MCP-RL-w61-joint/work/w61/pool'
        pool.mkdir(parents=True);(pool/'P08-HOLD').touch()
        env.update(HANDOFF_REV=rev,PYTHONPATH=str(final/'scripts'))
        tmux=[str(tools/'tmux')]
        try:
            sp.run([*tmux,'new-session','-d','-s','isolated-keeper','-c',str(root),'exec /usr/bin/sleep 120'],env=env,check=True)
            assert socket.is_socket()
            result=sp.run(['/usr/bin/python3','-B',str(SCRIPT),'child',mode],cwd=final,env=env,timeout=50)
            if result.returncode:
                for log in (final/'work/p04/P08-speed').glob('*.log'):
                    print(log.name,log.read_text()[-1300:])
                raise RuntimeError('fixture failure: '+mode)
        finally:
            if socket.is_socket():
                sp.run([*tmux,'kill-server'],env=env,check=False)
if __name__=='__main__':
    if sys.argv[1:2]==['child']:child(sys.argv[2])
    else:
        for mode in ('success','failure','stale'):test(mode)
