"""Finite recovery and stop-study dispatch. Wait without holding W61 slots."""
from pathlib import Path
import fcntl,json,os,subprocess as sp,sys,time
from p03.cmd_post import read,sha,check,save,POOL,BASE,FLAGS,END,SER
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'work/p03'
REV=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
def job(key):return 'P03-dev-'+key
def spec(module,args,ram=2,gpu=0,scratch=1,dest=None):
    return dict(module='p03.'+module,args=[str(a) for a in args],cores=2 if gpu else 1,ram=ram,gpu=gpu,scratch=scratch,dest=dest)
def lease(k):
    p=POOL/(k+'.json')
    return read(p) if p.exists() else {}
def observe(k,z,r,p):
    t=lease(k)
    if not t:
        if r['state']=='submitted' and (p is None or p.poll() is not None):
            r.update(state='reconcile',reason='uncertain launch')
        return
    check(t['runtime']==str(ROOT) and t['command'][1:]==['-B','-u','-m',z['module'],*z['args']],'ticket binding')
    path=OUT/(z['dest'] or k)
    r.update(state=t['state'],pid=t.get('pid'),directory=str(path),ticket=str(POOL/(k+'.json')))
    for name in ('live','status'):
        f=path/(name+'.json')
        if not f.exists():continue
        v=read(f)
        if isinstance(v.get('rows'),dict):r['closed']=len(v['rows'])
        r.update({a:v[a] for a in ['active','successes','branch_steps','update','actor_delta','physics_steps','optimizer_steps','first_warning','panel','gate_ok','all_checks_passed'] if a in v})
    if t['state']=='ended':
        rec=next((path/f for f in ('summary.json','result.json','receipt.json') if (path/f).exists()),None)
        if t.get('exit_code')!=0 or not rec:
            r.update(state='technical_failure',reason='missing receipt or failed lease',code=t.get('exit_code'))
        else:r.update(state='done',receipt=str(rec),sha256=sha(rec),lease_sha=sha(Path(r['ticket'])))
    elif not Path('/proc',str(t['owner_pid'])).exists():r.update(state='reconcile',reason='missing owner')
def serve(name,plan,ready,capacity):
    check(os.getenv('TMUX') and os.getenv('CODEX_HOOK')=='0' and ROOT.name.endswith(REV[:12]),'frozen tmux')
    root=OUT/name
    root.mkdir(exist_ok=True)
    with (root/'lock').open('a') as lk:
        fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
        f=root/'status.json';g=root/'plan.json'
        if not g.exists():save(g,plan)
        check(read(g)==plan,'plan drift')
        d=read(f) if f.exists() else dict(source=REV,plan_sha=sha(g),planned=len(plan),started=time.time(),rows={k:dict(state='pending') for k in plan},**FLAGS)
        check(d['source']==REV and d['plan_sha']==sha(g),'source drift')
        rows=d['rows'];proc={}
        while True:
            for k,r in rows.items():
                if r['state'] in END:continue
                p=proc.get(k)
                if p:p.poll()
                try:observe(k,plan[k],r,p)
                except Exception as err:r.update(state='reconcile',reason=repr(err))
            busy=sum(r['state'] in ('running','waiting','submitted') for r in rows.values())
            for k,z in plan.items():
                r=rows[k]
                if r['state']!='pending' or busy>=capacity:continue
                try:
                    state,why=ready(k,z,rows)
                    if state=='pending':continue
                    if state=='blocked':
                        r.update(state=state,reason=why);continue
                    check(state=='ready' and not lease(k) and not (OUT/(k+'.issued')).exists(),'unknown state or duplicate')
                    cmd=['bash','scripts/p03/launch.sh',k,*map(str,[z['cores'],z['ram'],z['gpu'],z['scratch']]),z['module'],*z['args']]
                    r.update(state='submitted',gate=why,submitted=time.time())
                    save(f,d)
                    proc[k]=sp.Popen(cmd,cwd=ROOT,env=dict(os.environ,CODEX_HOOK='0',P03_SHA=REV))
                    r['owner']=proc[k].pid
                    print(k,r['owner'],flush=True)
                    busy+=1
                except Exception as err:r.update(state='reconcile',reason=repr(err))
            d.update(updated=time.time(),ended=sum(r['state']=='done' for r in rows.values()),
                closed=sum(r.get('closed',0) for r in rows.values()),issues=[k for k,r in rows.items() if r['state'] in END and r['state']!='done'])
            if all(r['state'] in END for r in rows.values()):
                save(f,dict(d,finished=time.time()));return
            save(f,d)
            time.sleep(15)
def stable():
    from p03.cmd_post import load_plan,prior,series_state
    plan={job('E09stable-'+tag):spec('cmd_stability',tag.split('-')) for tag in load_plan()}
    def readiness(k,z,rows):
        key=prior('-'.join(z['args']))
        t=lease(key)
        if t.get('state')=='ended':
            if t['exit_code']:return 'blocked','evaluation failed'
            return 'ready',dict(source=key)
        if series_state().get(key,{}).get('state') in END:return 'blocked','evaluation unavailable'
        return 'pending',None
    serve('E09stable',plan,readiness,1)
if __name__=='__main__':
    check(sys.argv[1]=='stability','mode')
    stable()
