"""Linux/WSL, CPU only. Run: PYTHONPATH=scripts python3 -B -m p08.fast_worker_test

Use real W61 claim/write, flocks, taskset, two lease owners and the unmodified
worker entry point in a separate temp tree. Substitute resource readings, the
two Git identities, graph hooks, tiny synthetic outputs and the pairing clock.
No D57 access, GPU, science runs, publication or changes to real job state.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import tempfile
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
if Path(sys.path[0]).resolve() == HERE:
    del sys.path[0]
sys.path.insert(0, str(HERE.parent))
from p08 import fast_lease as lease
from p08.queue import plan

REV = 'a' * 40
JOBS = ['P04-dev-P8-fit-' + arm + '-7914' for arm in ('holdonly', 'swaponly')]

# Only the synthetic code below runs in the disposable worker tree.
COMMON = """
import os, json, hashlib
from pathlib import Path
ROOT = Path.cwd()
W = ROOT / 'work/p04'
POOL = Path(os.environ['W61_POOL'])/'jobs'
def revision():return os.environ['P04_SHA']
def now():return 'fixture'
def read(p):return json.loads(p.read_bytes())
def put(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj))
    t.replace(p)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok, why):
    if not ok: raise ValueError(why)
"""
TRAIN = """
from p07.common import *
def record(path,rev,arm,seed):
    cp=path/'update-000512.pt'
    with cp.open('xb') as f:f.write(path.name.encode())
    return dict(id=path.name,source=rev,actual_arm=arm,seed=seed,optimizer_steps=16384,
                update=512,physics_steps=838860800,training_complete=True,
                wrapper=sha(Path(__file__)),checkpoint=dict(sha256=sha(cp)))
def train(path,rev,kind,arm,seed):
    assert kind=='train'
    (path/'solo').touch(exist_ok=False)
    return record(path,rev,arm,seed)
"""
GRAPH = """
from contextlib import contextmanager
from types import SimpleNamespace
@contextmanager
def enabled(active):
    yield SimpleNamespace(stats=lambda:dict(graph_active=active))
"""
VECTOR = """
from p08.train import *
import time
def train_many(paths,rev,specs,updates,graph):
    assert updates==512 and len(paths)==len(specs)==2
    tickets=[read(POOL/(p.name+'.json')) for p in paths]
    assert all(t['state']=='running' for t in tickets)
    assert tickets[0]['pid']==os.getpid() and tickets[0]['slots']!=tickets[1]['slots']
    # Hold the paired window open so the follower can observe the leader.
    time.sleep(.12)
    with (W/'leader').open('x') as f:f.write(str(os.getpid()))
    result=[]
    for path,(arm,seed) in zip(paths,specs):
        put(path/'backend.json',dict(graph_active=graph))
        result.append(record(path,rev,arm,seed))
    return result
"""
# Simulate the passage of the pairing window only in designated fallback cases.
CLOCK = """
import os
if os.environ.get('LOCAL_EXPIRE')=='yes':
    import time
    start=time.monotonic()
    time.monotonic=lambda: start+(time.perf_counter()-start)*10000
    time.sleep=lambda _:None
"""


def read(p):
    return json.loads(p.read_bytes())


def owner(mode, job, peer, permit):
    # This function is reachable only with a deliberately constructed local fixture.
    root = Path.cwd().parent
    assert (root/'fixture').is_file() and root.name.startswith('p08-local-')
    lease.BASE, lease.OLD = root, Path.cwd()
    lease.BACKEND = root / ('MCP-RL-p04-'+REV[:12])
    lease.HERE = lease.BACKEND/'scripts/p08'
    lease.WORKER = lease.HERE/'fast_worker.py'
    lease.POOL, lease.W = root/'pool', lease.OLD/'work/p04'
    assert str(lease.POOL) == os.environ['W61_POOL']
    sys.path.insert(0, str(lease.OLD/'scripts'))
    from w61 import lease as w61
    assert w61.POOL == lease.POOL
    w61.resources = lambda: dict(total_cpu_cores=0., quota_cores=25., available_ram_gib=64.,
                                 free_gpu_mib=96000, scratch_free_gib=256., scratch_free_inodes=100000,
                                 io_pressure_pct=0.)
    lease.git = lambda r,*args: (lease.REV if r==lease.OLD else REV) if args[0]=='rev-parse' else ''
    lease.time = SimpleNamespace(sleep=lambda _: time.sleep(.01), time=time.time)
    arm, seed = job.split('-')[-2:]
    return lease.main(job,mode,arm,seed,peer,permit)


def run_case(mode, case):
    with tempfile.TemporaryDirectory(prefix='p08-local-') as tmp:
        root = Path(tmp).resolve()
        (root/'fixture').touch()
        old=root / ('MCP-RL-p04-'+lease.REV[:12])
        new=root / ('MCP-RL-p04-'+REV[:12]) / 'scripts/p08'
        pool=root/'pool'
        jobs=pool/'jobs'
        w=old/'work/p04'
        scripts=old/'scripts'
        for p in (new,jobs,w/'P08-learn',scripts/'p08',scripts/'p07',scripts/'w61',root/'bin'):
            p.mkdir(parents=True)
        (root/'bin/python').symlink_to(sys.executable)
        for pkg in ('p07','p08','w61'):
            (scripts/pkg/'__init__.py').touch()
        for file in ('lease.py','sampling_cpu_margin.py','startup_cpu.py'):
            shutil.copyfile(HERE.parent/'w61'/file,scripts/'w61'/file)
        for path,data in [(scripts/'p07/common.py',COMMON),(scripts/'p08/train.py',TRAIN),
                          (new/'fast_graph.py',GRAPH+CLOCK),(new/'fast_vector.py',VECTOR)]:
            path.write_text(data)
        shutil.copyfile(HERE/'fast_worker.py',new/'fast_worker.py')
        (new/'fast_launch.sh').touch()
        cpus=sorted(os.sched_getaffinity(0))
        cfg=dict(physical_slots=2,cpu_groups=[[cpus[0]],[cpus[-1]]],startup_s=60,spare_cpu=3,
                 spare_ram_gib=3,spare_gpu_mib=1200,spare_scratch_gib=6,max_io_pressure_pct=12,
                 spare_inodes=12000)
        (pool/'capacity.json').write_text(json.dumps(cfg))
        rows=plan('learn')
        registration=dict(source=lease.REV,line='learn',rows=rows,deadline=None,kill_on_conversation_end=False)
        raw=json.dumps(registration).encode()
        assert hashlib.sha256(raw).hexdigest()==lease.PLAN_SHA
        (w/'P08-learn/plan.json').write_bytes(raw)
        a,b=JOBS
        peers={a:b,b:a} if mode!='graph' else {}
        allowed=[a,b] if mode!='graph' else [a]
        if case=='unapproved':allowed=[]
        if case=='asymmetric':peers[b]=b
        permit=root/'approval.json'
        proof='fixture'
        if case in ('update','bad_update'):
            (new/'v2_batch.py').touch()
            (new/'v2_graph.py').write_text(GRAPH.replace('graph_active=active',
                'capture_count=1,optimizer_steps=16384,replays=16380'))
            proof=dict(job='P04-dev-P8-speed-check-02',mode=mode,checks={'speed':True},
                       update_graph=case=='update')
        permit.write_text(json.dumps(dict(mode=mode,base_rev=lease.REV,backend_rev=REV,
                                          version=2,gate=proof,allowed_jobs=allowed,peers=peers)))
        if case=='disabled':(root/'DISABLE').touch()
        group='__'.join(sorted(JOBS))
        if case=='stale':
            (root/(group+'.json')).write_text(json.dumps(dict(route='native',group=group,
                                                               approval_sha256='0'*64)))
        env=dict(os.environ,PATH=str(root/'bin')+':'+os.environ['PATH'],PYTHONPATH=str(scripts),
                 PYTHONDONTWRITEBYTECODE='1',P04_SHA=lease.REV, CODEX_HOOK='0',W61_POOL=str(pool),
                 CUDA_VISIBLE_DEVICES='',LOCAL_EXPIRE='yes' if case in ('missing','asymmetric') else 'no')
        def launch(j):
            return sp.Popen([sys.executable,'-B',str(Path(__file__).resolve()),'owner',mode,j,
                             peers.get(j,'none'),str(permit)],cwd=old,env=env,
                            stdout=sp.PIPE,stderr=sp.STDOUT,text=True)
        def finish(p,success=True):
            output=p.communicate(timeout=15)[0]
            errors=[f.read_text() for f in w.glob('*.log')]
            assert (p.returncode==0)==success, (case,output,errors)
        if case in ('unapproved','asymmetric','stale','bad_update'):
            finish(launch(a),False)
            assert not (w/a).exists() and not (w/b).exists()
            return
        if case=='pair':
            children=[launch(b),launch(a)]
            for child in children:finish(child)
        else:
            finish(launch(a))
            if case=='missing':finish(launch(b))
        route=mode if case in ('pair','solo','update') else 'native'
        for j in allowed:
            ticket = read(jobs/(j+'.json'))
            assert ticket['state']=='ended' and ticket['exit_code']==0
            assert ticket['command']==['python','-B','-u','-m',*rows[j]['command']]
            assert ticket['executed_command'][3]==str(new/'fast_worker.py')
            assert ticket['backend_rev']==REV and ticket['base_rev']==lease.REV
            assert (w/(j+'.issued')).read_text().strip()==lease.REV
            r=read(w/j/'result.json')
            m=r['implementation']
            assert m['approval_sha256']==ticket['approval_sha256']==lease.digest(permit.read_bytes())
            assert m['route']['route']==route and r['id']==j and not r['blocked']
            assert m['worker']==ticket['backend_files']['scripts/p08/fast_worker.py']
            metadata=read(w/j/'backend.json')
            assert metadata.get('graph',metadata)['graph_active']==(route in ('both','graph'))
            assert (w/j/'solo').exists()==(route in ('native','graph'))
            assert r['actual_arm']==j.split('-')[-2] and r['seed']==7914
        if case=='pair':
            assert (w/'leader').read_text()==str(read(jobs/(a+'.json'))['pid'])
            assert read(w/a/'implementation.json')==read(w/b/'implementation.json')
        assert not (w/'leader').exists() or case=='pair'
        # No re-issue and no lock leakage.
        first=(jobs/(a+'.json')).read_bytes()
        finish(launch(a),False)
        assert first==(jobs/(a+'.json')).read_bytes()
        for path in pool.glob('slot-*.lock'):
            with path.open('a')as handle:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)


def test():
    assert sys.platform.startswith('linux') and not os.environ.get('W61_SLOTS')
    for mode,case in [('vector','pair'),('both','pair'),('graph','solo'),('graph','disabled'),('graph','update'),('graph','bad_update'),
                      ('vector','missing'),('graph','unapproved'),('vector','asymmetric'),('vector','stale')]:
        run_case(mode,case)
        print('PASS',mode,case,flush=True)

if __name__=='__main__':
    if sys.argv[1:2]==['owner']:sys.exit(owner(*sys.argv[2:]))
    test()
