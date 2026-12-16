"""Read the original runtime registries and the one W61 publisher's receipts."""
from pathlib import Path
import os,subprocess as sp
from p07.common import ROOT,W,BASE,POOL,read,check,sha,now
from p08.v3_plan import (CONFIG,PLAN,LINES,PRIOR,FINAL_JOB,FINAL_ROOT,PUB,D,
                         job,task)

def root(rev):
    return BASE/('MCP-RL-p04-'+rev[:12])

def verify_publication(k,source,ticket_sha):
    f=PUB/'complete'/(k+'.json')
    proof=read(f)
    check(proof['source']==source and proof['ticket_sha256']==ticket_sha and
          proof['job']==k and proof['assets'],'release identity '+k)
    ids=[]
    for x in proof['assets']:
        name=x['name']
        check(name.startswith(k+'-') and Path(name).name==name and x['state']=='uploaded' and
              x['source']==source and x['size']>0 and len(x['sha256'])==64 and
              x==read(PUB/'proofs'/(name+'.json')),'release metadata '+k)
        ids.append(x['id'])
    check(len(ids)==len(set(ids)),'duplicate asset '+k)
    return ids

def evidence(k,source,*,publish=True):
    home=root(source)
    w=home/'work/p04'
    f=POOL/(k+'.json')
    t=read(f)
    check(t['job']==k and t['state']=='ended' and t['exit_code']==0 and
          t['runtime']==str(home) and (w/(k+'.issued')).read_text().strip()==source,'terminal lease '+k)
    p=w/k/'result.json';r=read(p)
    check(r['id']==k and r['source']==source and not r.get('blocked',False),'result '+k)
    h=sha(f)
    return dict(lease=h,result=sha(p),assets=verify_publication(k,source,h)if publish else [])

def old_snapshot(deep=False):
    jobs={};assets=set();queues={};done=0;delivered=0;all_done=True;ids=set()
    for line,spec in LINES.items():
        rev=spec['source']; q=root(rev)/'work/p04'/('P08-'+line)
        state=read(q/'status.json');p=q/'plan.json'
        check(spec['registry']==sha(p)==state['registry'] and rev==state['source'] and
              len(state['tasks'])==spec['jobs'] and set(read(p)['rows'])==set(state['tasks']),
              'previous registry '+line)
        check(not ids.intersection(state['tasks']),'duplicate P08 identity')
        ids.update(state['tasks'])
        complete=[k for k,v in state['tasks'].items() if v['stage']=='done']
        signed=[k for k in complete if state['tasks'][k].get('assets')]
        done+=len(complete);delivered+=len(signed)
        ready=bool(state.get('finished') and not state['issues'] and not state['active']
                   and len(complete)==len(signed)==spec['jobs']==state['delivered'])
        all_done=all_done and ready
        queues[line]=dict(total=spec['jobs'],done=len(complete),receipts=len(signed),ready=ready,
                          active=state['active'],issues=state['issues'],held=state['held'])
        if deep:
            for k in signed:
                v=evidence(k,rev);t=state['tasks'][k]
                check(all(t[key]==x for key,x in v.items()) and not assets.intersection(v['assets']),
                      'previous receipt '+k)
                jobs[k]=v;assets.update(v['assets'])
    check(len(ids)==665,'original registration count')
    complete_file=FINAL_ROOT/'P08-final/complete.json'
    final=(complete_file.is_file() and (PUB/'complete'/(FINAL_JOB+'.json')).is_file())
    if final:
        check(read(complete_file)==read(PUB/'complete'/(FINAL_JOB+'.json')),'P08-final pointer')
        if deep:
            jobs[FINAL_JOB]=evidence(FINAL_JOB,PLAN['final'])
            r=read(FINAL_ROOT/FINAL_JOB/'result.json')
            check(r['completed']==575 and r['status'] in ('complete','inspect'),'final report scope')
    prior=True
    for k in PRIOR:
        f=PUB/'complete'/(k+'.json')
        if not f.is_file():prior=False
        elif deep:jobs[k]=evidence(k,read(f)['source'])
    return dict(at=now(),done=done,delivered=delivered,queues=queues,final=final,
                prior=prior,ready=bool(all_done and final and prior),verified=jobs)

def frozen():
    rev=sp.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    check(os.getenv('CODEX_HOOK')=='0' and ROOT==Path.cwd()==root(rev)==ROOT.resolve()
          and not sp.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT),
          'immutable source')
    check(sp.run(['git','merge-base','--is-ancestor',PLAN['previous_source'],rev],cwd=ROOT).returncode==0,
          'missing V3 base')
    return rev

def verify_barrier(rev):
    f=D/'predecessors.json';z=read(f)
    check(z['source']==rev and z['protocol']==sha(CONFIG) and z['ready'] and
          z['done']==z['delivered']==665 and z['final'] and z['prior'] and
          len(z['verified'])==665+1+len(PRIOR) and
          read(D/'sealed.json')==dict(source=rev,sha256=sha(f)),'P08 release boundary')
    check(old_snapshot()['ready'],'previous queues changed')
    return sha(f)

def check_ticket(stage,rev,require_publication=False):
    k,cost,args=task(stage)
    ev=evidence(k,rev,publish=require_publication)
    t=read(POOL/(k+'.json'));folder=W/k;r=read(folder/'result.json')
    check(t['command']==['python','-B','-u','-m',*args] and
          t['deadline'] is None and not t['kill_on_conversation_end'] and not t['wall_deadline_enabled']
          and t['demand']==dict(zip(('cores','ram_gib','gpu_mib','scratch_gib'),cost)),
          'stage command '+stage)
    check(r['stage']==stage and r['protocol']==sha(CONFIG) and r['production'] is False and
          r['automatic_switch'] is False and r['positions']==0 and
          r['barrier']==sha(D/'predecessors.json'),'study scope '+stage)
    check(r['files']=={p.relative_to(folder).as_posix():sha(p)for p in folder.rglob('*')
                       if p.is_file() and p!=folder/'result.json'},'study outputs '+stage)
    return r,ev

def prior_receipt(stage):
    f=D/'accepted'/(stage+'.json')
    x=read(f);k=job(stage)
    check(x['source']==frozen() and x['id']==k and x['lease']==sha(POOL/(k+'.json'))
          and x['result']==sha(W/k/'result.json'),'prior binding '+k)
    return read(W/k/'result.json')
