"""P08 one-off width control. Original 6 remain in their own tmux session.
Use the frozen 8-update probe entry and W61 admission. Never signal workers.
"""
from pathlib import Path
from datetime import datetime
import fcntl,hashlib,json,os,shutil,subprocess as sp,time

B=Path('/root/autodl-tmp')
REV='cb492185223528d1cd6bb95f3f61f1c129f7e9f2'
REG='4a2573fc4f345aab669de6d4682b9e3ab4693344a9f677d9a7eeef0ea9ca600b'
R=B/('MCP-RL-p04-'+REV[:12])
W=R/'work/p04'
P=B/'MCP-RL-w61-joint/work/w61/pool'
J=P/'jobs'
Q=W/'P08-learn'
D=B/'P08-width-20261216'
PREFIX='P04-dev-P8-'
OLD=[PREFIX+'fit-'+x for x in ('holdband-7916','swapband-7916','coupled-8014','peak-8014','swap-8014','band-8014')]
PROBES={PREFIX+f'w14-{i:02}':8111+i for i in range(8)}
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def check(v,msg):
    if not v:raise ValueError(msg)
def state():
    s=read(Q/'status.json')
    check(s['source']==REV and s['registry']==REG==sha(Q/'plan.json') and not s['issues']
          and not s['held'] and not (Q/'HOLD').exists() and not (P/'P08-HOLD').exists()
          and not (D/'DISABLE').exists() and set(s['active'])==set(OLD),'unavailable')
    return s
def cpu():
    return int(Path('/sys/fs/cgroup/cpu.stat').read_text().split()[1])
def sample():
    cmd=['nvidia-smi','--query-gpu=memory.used,memory.free,utilization.gpu,power.draw','--format=csv,noheader,nounits']
    gpu=sp.check_output(cmd,text=True).strip()
    pids=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    info={}
    for k in OLD+list(PROBES):
        if not (J/(k+'.json')).exists():continue
        t=read(J/(k+'.json'))
        f=W/k/'live.json'
        info[k]=dict(state=t['state'],pid=t.get('pid'),update=read(f)['update'] if f.is_file() else 0)
    row=dict(at=now(),unix=time.time(),gpu=gpu,pids=[int(p)for p in pids.split()],cpu_us=cpu(),jobs=info)
    with (D/'observations.jsonl').open('a')as f:f.write(json.dumps(row)+'\n')
    return row
def main():
    check(Path(__file__).resolve().parent==D==D.resolve() and Path.cwd()==R
        and os.getenv('TMUX') and os.environ.get('CODEX_HOOK')=='0','observer identity')
    lock=(D/'launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    check(sp.check_output(['git','rev-parse','HEAD'],text=True).strip()==REV and not
          sp.check_output(['git','status','--porcelain','--untracked-files=no']),'source')
    check(shutil.disk_usage(W).free/2**30>80,'disk')
    s=state()
    check(all(s['tasks'][PREFIX+f'fit-{arm}-{seed}']['stage']=='new'
        for arm in ('coupled','peak','swap','band') for seed in (8015,8016)),'future fits')
    check(not (D/'manifest.json').exists(),'no repeats')
    for k in PROBES:
        check(not (J/(k+'.json')).exists() and not (W/k).exists() and not
              list(B.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied probe')
    check({p.stem for p in J.glob('P04-dev-P8-*.json') if read(p)['state']!='ended'}==set(OLD),'foreign jobs')
    baseline=sample()
    check(sorted(baseline['pids'])==sorted(r['pid']for r in baseline['jobs'].values()) and
          all(r['state']=='running' and 0<r['update']<400 for r in baseline['jobs'].values()),'baseline')
    check(int(baseline['gpu'].split(',')[1])>=8*4400+1200,'memory')
    with (D/'manifest.json').open('x') as f:
        json.dump(dict(at=now(),source=REV,registry=REG,controller=sha(Path(__file__)),
           control=baseline,probes=PROBES,updates=8,deadline=None,scientific_positions=0,
           test='compare summed rates over common full-width window against both six-worker flanks; check existing worker speed separately'),f)
    jobs={}
    try:
        for k,seed in PROBES.items():
            state()
            check(not (J/(k+'.json')).exists(),'probe already issued')
            jobs[k]=sp.Popen(['bash','scripts/p04/launch.sh',k,'1','4','4400','1',
                        'p08.train',k,'probe','coupled',str(seed)],cwd=R,
                        env=dict(os.environ,P04_SHA=REV,CODEX_HOOK='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'))
            print(now(),k,jobs[k].pid,flush=True)
    finally:
        while any(p.poll() is None for p in jobs.values()):
            try:sample()
            except Exception as exc:print(now(),type(exc).__name__,flush=True)
            time.sleep(5)
        for p in jobs.values():p.wait()
    check(len(jobs)==8 and all(p.returncode==0 for p in jobs.values()),'probe exits')
    last=sample()
    for k in PROBES:
        r=read(W/k/'result.json')
        check(r['id']==k and not r['blocked'] and r['status']=='probe' and r['update']==8
            and r['source']==REV and r['optimizer_steps']==256 and r['physics_steps']==13107200,'budget')
    print(now(),'complete',flush=True)
    # Collect the recovery flank in units of finished updates, no wall deadline.
    while True:
        z=sample()
        if all(z['jobs'][k]['state']=='ended' or z['jobs'][k]['update']>=last['jobs'][k]['update']+8 for k in OLD):break
        time.sleep(6)
    print(now(),'recovery recorded',flush=True)
if __name__=='__main__':main()
