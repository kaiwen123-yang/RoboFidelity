"""Single-owner P08 queues, on the original W61 pool. No deadline, no re-issue."""
from pathlib import Path
import os,json,subprocess as sp,time,collections,sys,hashlib,datetime,shutil,traceback
ROOT=Path(__file__).resolve().parents[2]
W=ROOT/'work/p04'
BASE=ROOT.parent
POOL=BASE/'MCP-RL-w61-joint/work/w61/pool'
J=POOL/'jobs'
PUB=BASE/'P04-release-20261212-d57'
PREFIX='P04-dev-P8-'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat(timespec='seconds')
def put(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False))
    t.replace(p)
def check(ok,msg):
    if not ok:raise ValueError(msg)
def plan(line):
    rows={}
    def add(label,module,arg,cost,n,phase,width,needs=(),match=None):
        key=PREFIX+label
        check(key not in rows,'duplicate')
        rows[key]=dict(job=key,command=['p08.'+module,key,*map(str,arg)],cost=cost,n=n,
            phase=phase,width=width,needs=[PREFIX+x for x in needs],match=PREFIX+match if match else None)
    if line=='timing':
        for i in range(900,948):
            add(f't-{i}','native',[i],[1,4,0,4],14,int(i>=908),6)
    elif line=='bench':
        for j,width in enumerate((3,6,9,12)):
            for i in range(800,836):
                add(f'b{width}-{i}','native',[i],[1,4,0,4],8,j,width,match=f'b3-{i}' if j else None)
    elif line=='candidate':
        for i in range(900,948):
            add(f'c-{i}','candidate',[i],[1,6,0,5],12,int(i>=908),5)
    elif line=='dynamics':
        for i in range(90):
            add(f'dyn-{i:02d}','dynamics',[i],[1,4,0,1],0,int(i>=5),3)
    elif line=='rigid':
        for i in range(90):
            add(f'r-{i:02d}','rigid',[i],[1,6,5600,2],320,int(i>=5),5)
    else:
        from p08.training_plan import register
        register(line,add)
    return rows

def main(line):
    import fcntl
    rev=sp.check_output(['git','rev-parse','HEAD'],text=True).strip()
    check(os.environ.get('TMUX') and os.environ.get('CODEX_HOOK')=='0' and
        ROOT==Path.cwd() and ROOT.name=='MCP-RL-p04-'+rev[:12] and os.getenv('P04_SHA')==rev,'owner')
    lock=(POOL/f'p08-{line}.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    d=W/('P08-'+line);d.mkdir(exist_ok=True)
    reg=d/'plan.json';state=d/'status.json'
    rows=plan(line)
    spec=dict(source=rev,line=line,rows=rows,deadline=None,kill_on_conversation_end=False)
    if not reg.exists():put(reg,spec)
    check(read(reg)==spec,'registration changed')
    s=read(state) if state.exists() else dict(source=rev,registry=sha(reg),start=now(),
        tasks={k:dict(stage='new') for k in rows},events=[],issues={})
    check(s['registry']==sha(reg) and s['source']==rev,'state identity')
    if s.get('finished'):return
    kids={};tasks=s['tasks']
    def mark(k,stage,**kw):
        t=tasks[k]
        if t['stage']!=stage:
            with (d/'events.jsonl').open('a') as f:
                f.write(json.dumps(dict(at=now(),job=k,stage=stage,**kw))+'\n')
        t.update(stage=stage,**kw)
    def inspect(k,row):
        t=tasks[k];ticket=J/(k+'.json');issued=W/(k+'.issued');folder=W/k
        if t['stage'] in ('done','failed','blocked'):return
        if not ticket.exists():
            if k in kids and kids[k].poll() is None:return
            check(t['stage']=='new' and not issued.exists() and not folder.exists(),'ambiguous issue')
            return
        rec=read(ticket)
        check(rec['job']==k and rec['runtime']==str(ROOT) and issued.read_text().strip()==rev and
            rec['command'][1:]==['-B','-u','-m']+row['command'],'ticket identity')
        if rec['state']!='ended':
            check(Path('/proc',str(rec['owner_pid'])).is_dir(),'lease owner lost')
            mark(k,rec['state'],pid=rec.get('pid'),started=rec.get('started'))
            return
        check(rec['exit_code']==0,'lease exit '+str(rec['exit_code']))
        path=folder/'result.json';r=read(path)
        check(r['id']==k and r['source']==rev and not r['blocked'] and r['positions']==row['n']
            and 0<=r['physical']<=row['n'],'worker validation '+r['status'])
        if row['match']:
            ref=tasks[row['match']]
            check(ref['stage']=='done' and r['signature']==ref['signature'],'matched replication drift')
        mark(k,'done',physical=r['physical'],status=r['status'],lease=sha(ticket),result=sha(path),
            started=rec['started'],ended=rec['ended'],signature=r.get('signature'))
    while True:
        for p in kids.values():p.poll()
        for k,row in rows.items():
            try:inspect(k,row)
            except Exception as e:
                mark(k,'failed',error=str(e));s['issues'][k]=str(e)
            t=tasks[k]
            if t['stage']=='done' and 'assets' not in t:
                proof=PUB/'complete'/(k+'.json')
                if proof.exists():
                    a=read(proof)
                    check(a['source']==rev and a['ticket_sha256']==t['lease'] and a['assets'] and
                        all(x['state']=='uploaded' and x['size']>0 and len(x['sha256'])==64 for x in a['assets']),'release')
                    t.update(assets=[x['id'] for x in a['assets']],bytes=sum(x['size'] for x in a['assets']))
        active=[k for k,t in tasks.items() if t['stage'] in ('issued','submitted','waiting','running')]
        pending=[k for k,t in tasks.items() if t['stage']=='new']
        free=shutil.disk_usage(W).free/2**30
        held=(d/'HOLD').exists() or (POOL/'P08-HOLD').exists() or free<70
        phase=min((rows[k]['phase'] for k in active+pending),default=None)
        if line=='dynamics':
            # Consumers only, independent of native, PPO and release queues.
            reg0=read(ROOT/'experiments/terrain_memory/p08/runtime.json')['rigid']
            inputs=BASE/('MCP-RL-p04-'+reg0['source'][:12])/'work/p04/P08-rigid'
            upstream=read(inputs/'status.json')
            check(upstream['registry']==reg0['registry']==sha(inputs/'plan.json')
                and upstream['source']==reg0['source'],'source changed')
            for k in pending[:]:
                parent=upstream['tasks'][k.replace('-dyn-','-r-')]
                if parent['stage'] in ('failed','blocked'):
                    mark(k,'blocked',reason='source unavailable');pending.remove(k)
        if s['issues']:
            for k in pending:mark(k,'blocked',reason='technical error in line')
            pending=[]
        if not held:
            for k in pending:
                r=rows[k]
                if r['phase']!=phase or len(active)>=r['width']:break
                if any(tasks[j]['stage']!='done' for j in r['needs']):continue
                if line=='dynamics':
                    parent=upstream['tasks'][k.replace('-dyn-','-r-')]
                    if parent['stage']!='done' or not parent.get('assets'):continue
                    check(sha(inputs.parent/k.replace('-dyn-','-r-')/'result.json')==parent['result'],'input receipt')
                check(not (J/(k+'.json')).exists() and not list(BASE.glob('MCP-RL-p04-*/work/p04/'+k+'.issued')),'occupied '+k)
                mark(k,'issued',issued_at=now());put(state,s)
                env=dict(os.environ,P04_SHA=rev,CODEX_HOOK='0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
                if not r['cost'][2]:env['CUDA_VISIBLE_DEVICES']=''
                kids[k]=sp.Popen(['bash','scripts/p04/launch.sh',k,*map(str,r['cost']),*r['command']],env=env)
                active.append(k)
                print(now(),k,kids[k].pid,flush=True)
        counts=collections.Counter(t['stage'] for t in tasks.values())
        delivered=sum('assets'in t for t in tasks.values())
        s.update(at=now(),free_gib=round(free,2),held=held,phase=phase,active=active,counts=dict(counts),
                 n=len(rows),delivered=delivered,physical=sum(t.get('physical',0)for t in tasks.values()))
        if not active and not counts['new']:
            s.setdefault('compute_finished',now())
            if delivered==counts['done']:
                s.update(finished=now(),outcome='inspect' if s['issues'] else 'complete')
        put(state,s)
        if s.get('finished'):return
        time.sleep(12)
if __name__=='__main__':main(sys.argv[1])
