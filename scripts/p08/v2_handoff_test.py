"""CPU-only Linux rehearsal on a private tmux socket and disposable trees.

From the repository root run python3 -B scripts/p08/v2_handoff_test.py.
All physics, training, and release work is simulated. Signals are limited to
one childless fixture queue on the private socket and never target a user job.
"""
import hashlib,json,os,shutil,subprocess as sp,sys,tempfile,time
from pathlib import Path
SCRIPT=Path(__file__).resolve()
if sys.path and Path(sys.path[0]).resolve()==SCRIPT.parent:del sys.path[0]
REV='cb492185223528d1cd6bb95f3f61f1c129f7e9f2'
SRC=Path.cwd()/'scripts/p08'


def dump(p,x):
    t=p.with_name(p.name+'.fixture')
    t.write_text(json.dumps(x));t.replace(p)


def wait(fn):
    for _ in range(160):
        if fn():return
        time.sleep(.05)
    raise TimeoutError('fixture condition not reached')


def child(mode):
    from p08 import v2_switch as vs,queue
    sw=vs.sw
    root=Path(os.environ['HANDOFF_TMP'])
    rev=os.environ['HANDOFF_REV']
    assert root.name.startswith('v2-rehearsal-') and root==sw.BASE==sw.OLD.parent==sw.ROOT.parent
    assert root/'tmux'==Path(os.environ['TMUX_TMPDIR']) and Path(shutil.which('tmux'))==root/'bin/tmux'
    os.chdir(sw.ROOT)
    sw.Q.mkdir(parents=True);sw.D.mkdir(parents=True);vs.D.mkdir(parents=True);vs.J.mkdir(parents=True)
    rows=queue.plan('learn')
    dump(sw.Q/'plan.json',dict(source=REV,line='learn',rows=rows,deadline=None,kill_on_conversation_end=False))
    assert vs.sha(sw.Q/'plan.json')==sw.PLAN_SHA
    tasks={}
    jobs=list(rows)
    # A real mid-phase partition: 44 done, 4 old eval + 2 old fit active,
    # 94 new including a not-yet-issued 7915 pair and 8013/7916/8014-16.
    # Graph uses an odd number of remaining fits, including a singleton.
    n=51 if mode=='graph' else 50
    route='graph' if mode=='graph' else 'vector'
    initial=jobs[:n-6]
    active=jobs[n-6:n]
    remaining=jobs[n:]
    binding={}
    for j,row in rows.items():
        if j in remaining:
            tasks[j]=dict(stage='new');continue
        out=sw.Q.parent/j;out.mkdir()
        dump(out/'result.json',dict(id=j,source=REV,blocked=False,status='done',
                                     positions=row['n'],physical=row['n']))
        (sw.Q.parent/(j+'.issued')).write_text(REV+'\n')
        f=vs.J/(j+'.json')
        lease=dict(job=j,runtime=str(sw.OLD),state='ended',exit_code=0,
                   command=['python','-B','-u','-m',*row['command']],started='fixture',ended='fixture')
        binding[j]=lease
        if j in active:
            dump(f,dict(lease,state='running',owner_pid=os.getpid()))
            tasks[j]=dict(stage='running')
            dump(out/'live.json',dict(id=j,source=REV,update=482,optimizer_steps=482*32))
        else:
            dump(f,lease)
            tasks[j]=dict(stage='done',lease=vs.sha(f),result=vs.sha(out/'result.json'),assets=[42])
    dump(sw.Q/'status.json',dict(source=REV,registry=sw.PLAN_SHA,tasks=tasks,
         active=active,events=[],held=False,issues={},free_gib=400))
    gate=sw.W/vs.GATE;gate.mkdir()
    dump(vs.J/(vs.GATE+'.json'),dict(job=vs.GATE,runtime=str(sw.ROOT),state='ended',exit_code=0))
    (sw.W/(vs.GATE+'.issued')).write_text(rev+'\n')
    dump(gate/'physics.json',{'fixture':True})
    cfg=sw.ROOT/'experiments/terrain_memory/p08/accel_v2.json'
    flags={'optimizer','training','speed'}
    flags.update({'fixture','arithmetic'} if route=='graph' else {'physics','closed','sentinel'})
    receipt=dict(id=vs.GATE,source=rev,status='qualified',mode=route,protocol_sha=vs.sha(cfg),
                 checks={x:True for x in flags},files={'physics.json':vs.sha(gate/'physics.json')})
    if route=='vector':
        dump(gate/'result.json',receipt)
        assert vs.gate(rev)['job']==vs.GATE and vs.gate(rev)['update_graph'] is False
        flags.update({'fixture','arithmetic','incremental'})
    receipt.update(update_graph=True,checks={x:True for x in flags})
    dump(gate/'result.json',receipt)
    proof=vs.gate(rev)
    assert proof['update_graph'] is True and proof['mode']==route
    cases=[dict(mode='native'),dict(checks={}),dict(checks={'one':1}),dict(update_graph='false'),
           dict(checks={'paired':False}),dict(files={}),dict(source='0'*40),dict(protocol_sha='1'*64)]
    for name in flags:
        cases += [dict(checks={k:True for k in flags if k!=name}),
                  dict(checks={k:(False if k==name else True) for k in flags})]
    if route=='graph':
        cases.append(dict(update_graph=False))
        cases.append(dict(mode='vector',checks=dict.fromkeys(
                      ('optimizer','physics','closed','sentinel','fixture','arithmetic','incremental','training','speed'),True)))
    for change in cases:
        dump(gate/'result.json',dict(receipt,**change))
        try:vs.gate(rev)
        except ValueError:pass
        else:raise AssertionError(change)
    dump(gate/'result.json',receipt)
    eligible=21 if route=='graph' else 22
    assert vs.capacity(sw.status(),rows,route)==eligible
    assert vs.tail(sw.status(),rows)[0]
    for f in active[-2:]:
        path=sw.Q.parent/f/'live.json';row=vs.read(path)
        dump(path,dict(row,update=100,optimizer_steps=3200))
        assert not vs.tail(sw.status(),rows)[0]
        dump(path,row)
    test=sw.status();test['tasks'][active[0]]['stage']='waiting'
    assert not vs.tail(test,rows)[0]
    # Exclude the first of the residual 7915 fits: its sibling cannot cross
    # the seed boundary to force a pair.
    assert vs.capacity(dict(tasks={j:dict(stage='new')for j in remaining[1:]}),rows)==20
    sw.new_session(False)
    wait(lambda:sw.pid() and sw.owns_lock(sw.pid()) and sw.status()['held'])
    owner=sw.identity(sw.pid())
    assert vs.preflight()[0]==rev
    (sw.POOL/'P08-HOLD').unlink()
    wait(lambda:not sw.status()['held'])
    if mode=='gate_fail':
        (gate/'physics.json').write_text('changed')
        vs.main()
        assert not sw.HOLD.exists() and sw.identity(sw.pid())==owner and not vs.APP.exists()
        assert vs.read(vs.D/'latest.json')['phase']=='native'
        print('PASS invalid proof, no hold and unchanged owner');return
    if mode=='launch_fail':
        original=sw.new_session
        def broken(fast):
            if fast:dump(vs.APP,dict(vs.read(vs.APP),base_rev='0'*40))
            original(fast)
        sw.new_session=broken
    if mode=='stale':
        old=vs.transfer
        def stale(who,*args):old([who[0],'-1'],*args)
        vs.transfer=stale
    # Allow the six existing emulated W61 jobs to finish naturally only
    # after the existing owner has acknowledged the drain.
    import threading
    def finish():
        wait(lambda:sw.HOLD.exists() and sw.status()['held'])
        assert sw.identity(sw.pid())==owner
        assert not vs.APP.exists() and not list(root.glob('dispatch-*'))
        for j in active:dump(vs.J/(j+'.json'),binding[j])
    t=threading.Thread(target=finish);t.start()
    err=None
    try:vs.main()
    except Exception as exc:
        if mode in ('graph','normal'):raise
        err=exc
    t.join()
    assert not sw.HOLD.exists()
    assert sw.pid() and sw.owns_lock(sw.pid())
    if mode=='stale':
        assert err and 'ownership' in str(err) and sw.identity(sw.pid())==owner
    elif mode=='launch_fail':
        assert err and (vs.D/'DISABLE').exists() and sw.identity(sw.pid())!=owner
    else:
        assert err is None and not (vs.D/'DISABLE').exists()
        hand=vs.read(vs.D/'switched.json')
        ap=vs.read(vs.APP)
        assert ap['gate']['update_graph'] is True and ap['mode']==route==hand['mode']
        assert hand['eligible_fits']==eligible and hand['phase1_new']==len(remaining) and hand['base_done']==n
        assert ap['allowed_jobs']==[j for j in remaining if vs.base.fit(rows[j])]
        assert not ap['peers'] if route=='graph' else len(ap['peers'])==eligible
    wait(lambda:len(list(root.glob('dispatch-*')))==6)
    dispatch={f.name[9:]:f.read_text().strip() for f in root.glob('dispatch-*')}
    accelerated=mode in ('normal','graph')
    assert all(k in remaining for k in dispatch)
    assert all(v==(route if accelerated and vs.base.fit(rows[k]) else 'native') for k,v in dispatch.items())
    assert any(v==route for v in dispatch.values())==accelerated
    assert all(vs.read(vs.J/(j+'.json'))==binding[j]for j in initial+active)
    print('PASS',mode,len(initial+active),'preserved,',len(remaining),'untouched at handoff,',
          sum(v==route for v in dispatch.values()),route,'and',
          sum(v=='native'for v in dispatch.values()),'native next')


def init(repo):
    def git(*a):return sp.check_output(['/usr/bin/git','-C',str(repo),*a],text=True).strip()
    git('init','-q')
    (repo/'.gitignore').write_text('work/\n__pycache__/\n')
    git('add','.')
    git('-c','user.name=Fixture','-c','user.email=fixture@localhost','commit','-qm','fixture')
    return git('rev-parse','HEAD')


def test(mode):
    with tempfile.TemporaryDirectory(prefix='v2-rehearsal-') as tmp:
        root=Path(tmp).resolve()
        old=root/('MCP-RL-p04-'+REV[:12]);new=root/'candidate'
        tools=root/'bin';tools.mkdir()
        tm=root/'tmux';tm.mkdir(mode=0o700);socket=tm/'handoff.sock'
        env=dict(PATH=str(tools)+':/usr/bin:/bin',HOME=str(root),TMUX_TMPDIR=str(tm),TMPDIR=str(root),
                 HANDOFF_TMP=str(root),CODEX_HOOK='0',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                 GIT_CONFIG_NOSYSTEM='1',LANG='C.UTF-8',TMUX='fixture')
        def shell(p,s):
            p.parent.mkdir(exist_ok=True,parents=True)
            p.write_text('#!/bin/bash\nset -e\n'+s+'\n');p.chmod(0o700)
        shell(tools/'tmux',f'unset TMUX; exec /usr/bin/tmux -f /dev/null -S "{socket}" "$@"')
        shell(tools/'git',f"""if [[ "$1" == '-C' ]]; then cd "$2"; shift 2; fi
[[ $PWD == {root}/* ]] || exit 88
if [[ $PWD == {old} && "$*" == "rev-parse HEAD" ]];then echo '{REV}';else exec /usr/bin/git "$@";fi""")
        for repo in (old,new):
            folder=repo/'scripts/p08';folder.mkdir(parents=True)
            for name in ['__init__.py','queue.py','training_plan.py']:
                (folder/name).write_text((SRC/name).read_text().replace('time.sleep(12)','time.sleep(.35)'))
            shell(repo/'scripts/p04/launch.sh',f'printf "native\\n" > {root}/dispatch-"$1"')
            (repo/'work/envs/d57/bin').mkdir(parents=True)
            (repo/'work/envs/d57/bin/python').symlink_to('/usr/bin/python3')
        for name in ('fast_worker.py','fast_lease.py','fast_manager.py','fast_rules.py','fast_switch.py',
                     'v2_manager.py','v2_switch.py'):
            src=(SRC/name).read_text().replace('/root/autodl-tmp',str(root))
            if name=='v2_switch.py':
                src=src.replace('time.sleep(2);','time.sleep(.15);').replace('time.sleep(6)','time.sleep(.1)')
            (new/'scripts/p08'/name).write_text(src)
        shell(new/'scripts/p08/fast_launch.sh',f'''if [[ "$2" == graph ]]; then [[ "$5" == none ]];fi
printf "%s\\n" "$2" > {root}/dispatch-"$1"''')
        cfg=new/'experiments/terrain_memory/p08/accel_v2.json'
        cfg.parent.mkdir(parents=True)
        dump(cfg,dict(base_rev=REV,eligible=['graph' if mode=='graph' else 'vector']))
        init(old);rev=init(new)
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
                for f in (final/'work/p04/P08-speed-v2').glob('*.log'):print(f.name,f.read_text()[-1300:])
                raise RuntimeError('fixture failure: '+mode)
        finally:
            if socket.is_socket():sp.run([*tmux,'kill-server'],env=env,check=False)


if __name__=='__main__':
    if sys.argv[1:2]==['child']:child(sys.argv[2])
    else:
        for mode in ('normal','graph','gate_fail','launch_fail','stale'):test(mode)
