"""Isolated one-card rate measurement. The W61 owner retains its lease until
every rank returns. A fresh process owns exactly one physical batch.
"""
from pathlib import Path
import os,sys,time,statistics as st,subprocess as sp,json
from p07.common import ROOT,check,put,read,now
from p08.v3_plan import specs,case,SHORT,LONG

def system_sample():
    query='memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu,clocks.sm'
    raw=sp.check_output(['nvidia-smi','--query-gpu='+query,'--format=csv,noheader,nounits'],text=True)
    used,free,busy,power,temp,clock=raw.strip().splitlines()[0].split(',')
    def optional(s):
        try:return float(s)
        except ValueError:return None
    row=dict(at=now(),mono=time.monotonic(),used_mib=int(used),free_mib=int(free),gpu_pct=int(busy),
             power_w=optional(power),deg_c=optional(temp),sm_mhz=optional(clock))
    stat=Path('/sys/fs/cgroup/cpu.stat')
    if stat.is_file():
        fields=dict(x.split()for x in stat.read_text().splitlines())
        row.update(cpu_us=int(fields['usage_usec']),throttled=int(fields.get('nr_throttled',0)))
    return row

def gpu_owners():
    a=sp.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return sorted(int(v.strip())for v in a.splitlines() if v.strip().isdigit())

def measure(folder,stage,index,rev,launcher=None):
    root=folder/f'wave-{index:02d}';root.mkdir()
    name,procs,width,physical=case(stage)
    batch=specs(stage)[index]
    rounds=SHORT['updates'] if stage.startswith('rate-')else LONG['updates']
    check(procs==len(batch) and all(len(x)==width for x in batch),'process count')
    children=[];logs=[];released=False;telemetry=[];fail=None
    t0=time.monotonic()
    def observe():
        sample=system_sample()
        sample['gpu_pids']=gpu_owners()
        telemetry.append(sample)
        with (root/'resources.jsonl').open('a') as f:f.write(json.dumps(sample)+'\n')
    observe()
    try:
        for rank in range(procs):
            path=root/f'worker-{rank}.txt'
            logs.append(path.open('x'))
            cmd=[sys.executable,'-B','-u']
            cmd+=['-m','p08.v3_worker'] if launcher is None else [str(launcher),str(root)]
            env=dict(os.environ,V3_LEADER=str(os.getpid()),CODEX_HOOK='0',OMP_NUM_THREADS='1',
                     MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            if launcher is not None:env['P08_LOCAL_PARENT']=str(os.getpid())
            children.append(sp.Popen([*cmd,stage,str(index),str(rank)],cwd=ROOT,env=env,
                                      stdout=logs[-1],stderr=sp.STDOUT))
        pids=sorted(c.pid for c in children)
        next_sample=0.
        while True:
            states=[p.poll()for p in children]
            if not released:
                if any(s is not None for s in states):
                    fail='child exited before shared start '+str(states)
                    break
                files=[root/f'worker-{i}/ready.json' for i in range(procs)]
                if all(f.is_file()for f in files):
                    for i,f in enumerate(files):
                        a=read(f)
                        check(a['rank']==i and a['pid']==children[i].pid,'invalid warmup')
                    start=time.monotonic()
                    put(root/'go.json',dict(time=start,at=now(),pids=pids))
                    released=True;next_sample=0
            if all(x is not None for x in states):break
            if time.monotonic()>=next_sample:
                observe()
                updates={}
                for v in root.glob('worker-*/lane-*/live.json'):
                    updates[str(v.parent.relative_to(root))]=read(v)['update']
                put(folder/'live.json',dict(stage=stage,at=now(),wave=index,workers=states,
                     pids=pids,released=released,updates=updates,resources=telemetry[-1]))
                next_sample=time.monotonic()+(4 if rounds<=12 else 15)
            time.sleep(.05 if not released else .25)
    finally:
        if not released:put(root/'cancel.json',dict(at=now(),reason=fail or 'incomplete rendezvous'))
        codes=[p.wait()for p in children]
        for log in logs:log.close()
    end=time.monotonic()
    check(released and codes==[0]*procs,fail or 'child errors '+str(codes))
    ranks=[read(root/f'worker-{i}/rank.json')for i in range(procs)]
    records=[]
    for i,r in enumerate(ranks):
        check(r['pid']==children[i].pid and r['owner']==os.getpid() and r['rank']==i and
              r['source']==rev and r['stage']==stage and r['wave']==index and
              r['clock']['release']==start and r['clock']['last']>start,'clock binding')
        check([(t['arm'],t['seed']) for t in r['records']]==batch[i],'learner identities')
        for t in r['records']:
            check(t['updates']==rounds and t['actions']==rounds*16384 and
                  t['steps']==32*rounds and t['physics']==1638400*rounds,'budget')
            records.append(dict(t,path=f'wave-{index:02d}/worker-{i}/'+t['directory']))
    steady_end=max(r['clock']['last']for r in ranks)
    overlap_end=min(r['clock']['last']for r in ranks)
    check(0<overlap_end-start<=steady_end-start<=end-t0,'wave clock')
    overlap=[x for x in telemetry if start<=x['mono']<=overlap_end]
    clean=bool(overlap) and all(x['gpu_pids']==pids for x in overlap)
    stable=[x for x in overlap if 'cpu_us'in x]
    cores=None if len(stable)<2 else (stable[-1]['cpu_us']-stable[0]['cpu_us'])/1e6/(stable[-1]['mono']-stable[0]['mono'])
    wall=end-t0;steady=steady_end-start
    summary=dict(stage=stage,index=index,processes=procs,lanes=width,workers=pids,
        worlds=width*procs*512,actions=rounds*16384*width*procs,steady_actions=(rounds-1)*16384*width*procs,
        wall_s=wall,steady_s=steady,common_s=overlap_end-start,steady_gpu_samples=len(overlap),
        exact_occupancy=clean,peak_gpu_mib=max(x['used_mib']for x in telemetry),
        mean_gpu_pct=st.mean(x['gpu_pct']for x in overlap) if overlap else None,
        cpu_cores=cores,checkpoint_readback=True,records=records)
    put(root/'wave.json',summary)
    print(now(),stage,index,'seconds',round(wall,3),'decisions/s',round(summary['steady_actions']/steady),
          'workers',procs,'width',width,'clean',clean,flush=True)
    return summary

def aggregate(waves):
    check(waves and all(x['stage']==waves[0]['stage'] for x in waves),'wave collection')
    def rate(actions,t):return sum(x[actions]for x in waves)/sum(x[t]for x in waves)
    def avg(key):
        values=[x[key]for x in waves if x[key] is not None]
        return st.mean(values) if values else None
    per=[x['steady_actions']/x['steady_s']for x in waves]
    records=[t for x in waves for t in x['records']]
    warn={key:sum(v['totals'][key]for v in records) for key in
          ('warn_linesearch','warn_solver','warn_other','falls','joint_limit_events','partial','complete')}
    return dict(stage=waves[0]['stage'],workers=waves[0]['processes'],lanes=waves[0]['lanes'],
        worlds=waves[0]['worlds'],waves=len(waves),policies=len(records),actions=sum(x['actions']for x in waves),
        wall_s=sum(x['wall_s']for x in waves),steady_s=sum(x['steady_s']for x in waves),
        inclusive_rate=rate('actions','wall_s'),steady_rate=rate('steady_actions','steady_s'),
        per_wave=per,peak_mib=max(x['peak_gpu_mib']for x in waves),
        mean_gpu_pct=avg('mean_gpu_pct'),mean_cpu=avg('cpu_cores'),events=warn,
        minimum_overlap=min(x['common_s']/x['steady_s'] for x in waves),
        clean=all(x['exact_occupancy'] for x in waves))

def run(folder,stage,rev):
    waves=[]
    for i in range(len(specs(stage))):
        wave=measure(folder,stage,i,rev)
        waves.append(wave)
        put(folder/'progress.json',aggregate(waves))
    return aggregate(waves),[r for w in waves for r in w['records']]
