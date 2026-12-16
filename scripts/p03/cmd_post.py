"""Independent E09 stop/restart audit. No training, evaluation replay or gate changes.

Start the supervisor in its own tmux session without a W61 lease. Only closed
evaluations create CPU tickets. Existing tickets and uncertain dispatches are
adopted or marked for review, never replaced.
"""
from pathlib import Path
from collections import Counter
import fcntl
import hashlib
import json
import os
import subprocess as sp
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT.parent
POOL = BASE/'MCP-RL-w61-joint/work/w61/pool/jobs'
SERIES = '47ed6f1f674426c55a61f711eb35c220999ae025'
PLAN_SHA = '69d13e85713a1bae614fa7f7cc7e7070d636947b5b3ae94cec14f67f05cad463'
E09 = '339f26553b459efa67700b8da4f29adf2c37d5fd'
SER = BASE/('MCP-RL-p03-'+SERIES[:12])/'work/p03/rigid-series'
TRAIN = BASE/('MCP-RL-p03-'+E09[:12])
PILOT = 'recover-7324-24'
PILOT_HASH = 'eaa22f955bdc715c61b62a2d8fa4727110c631d699181020cafdcd6ad1200333'
OUT = ROOT/'work/p03/E09post'
FLAGS = dict(deadline=None,wall_deadline_enabled=False,kill_on_conversation_end=False)
END = {'done','blocked','technical_failure','unissued','reconcile'}
RULE = dict(
    hz=50, before='50 endpoints preceding first zero-speed command, forward distance >=0.5 commanded',
    settled='last 11 decision endpoints of stop at planar speed <=0.05 m/s',
    speed='11 consecutive endpoints at >=0.8 requested along-heading speed within 75 decisions after release',
    progress='first 50 decision endpoints after release, integrated forward distance >=0.5 commanded',
    original='any 11 stable endpoints during stop, then speed AND progress',
    joint='before AND settled AND speed AND progress, complete episodes only',
    distance='project each observed velocity onto integrated commanded yaw before summing, dt=0.02 s',
    position_check='position increments projected on same heading, diagnostic only',
    failures='all stop trials retained. Incomplete episodes fail all gates and have no full-window medians.',
    scope='Idealized rigid kinematics at 50 Hz. No contact, support, or WBC readiness inference.')


def read(f):
    return json.loads(f.read_bytes())


def sha(f):
    with f.open('rb') as s:
        return hashlib.file_digest(s,'sha256').hexdigest()


def check(v,msg):
    if not v:
        raise ValueError(msg)


def save(f,x):
    tmp = f.with_name(f.name+f'.{os.getpid()}.partial')
    with tmp.open('w') as s:
        json.dump(x,s,sort_keys=True,allow_nan=False)
        s.flush()
        os.fsync(s.fileno())
    tmp.replace(f)


def key(tag):
    return 'P03-dev-E09post-'+tag


def prior(tag):
    return 'P03-dev-E09eval-'+tag


def load_plan():
    check(sha(SER/'plan.json')==PLAN_SHA,'frozen predecessor plan')
    plan = read(SER/'plan.json')
    ids = [PILOT]
    for k,r in plan.items():
        if not k.startswith('P03-dev-E09eval-'):
            continue
        tag = k.removeprefix('P03-dev-E09eval-')
        arm,seed,step = tag.split('-')
        check(r['module']=='p03.cmd_eval' and r['rev']==E09 and
              r['args']==[arm,seed,step,'--train-root',str(TRAIN)] and step in ('128','512'),'E09 plan drift')
        ids.append(tag)
    check(len(set(ids))==len(ids)==31,'unexpected number of assessments')
    return ids


def series_state():
    x = read(SER/'status.json')
    check(x['source']==SERIES and x['plan_sha']==PLAN_SHA,'predecessor state mismatch')
    return x['rows']


def sustained(mask):
    where = np.flatnonzero(mask)
    if len(where)<11:
        return -1
    found = np.flatnonzero(where[10:]-where[:-10]==10)
    return int(where[found[0]+10]) if len(found) else -1


def derive(x):
    # Row j is the endpoint after command j. Stop starts at command a and
    # release is command b. Endpoint b-1 is the last observed stopped state.
    y = x['vel']
    q = x['pose']
    a = x['stop']
    b = x['restart']
    u = x['request']
    omega = x['omega']
    check(y.shape==(600,384,18) and q.shape==(600,384,19) and u.shape==omega.shape==(600,384),
          'shape mismatch')
    first,why = x['first'],x['reason']
    check(np.array_equal(first==600,why==0) and np.all((first>=0)&(first<=600)),'first stop index')
    eligible = a>=0
    full = first==600
    check(eligible.sum()==320 and len(x['groups'])==12 and np.array_equal(eligible,b>=0),'stop population')
    heading = np.cumsum(omega*.02,axis=0)
    co,si = np.cos(heading),np.sin(heading)
    f = co*y[:,:,0]+si*y[:,:,1]
    speed = np.linalg.norm(y[:,:,:2],axis=2)
    dp = np.diff(q[:,:,:2].astype(float),axis=0,prepend=x['q0'][None,:,:2])
    path = dp[:,:,0]*co+dp[:,:,1]*si
    lateral = -dp[:,:,0]*si+dp[:,:,1]*co
    names = ('before','settled','speed','progress','original_stop','original','joint',
             'pre_position','post_position','post_position_joint')
    r = {n:np.zeros(384,dtype=bool) for n in names}
    for p in ('pre','post'):
        for label in ('command_m','projected_m','position_m','side_m','fraction'):
            r[p+'_'+label] = np.full(384,np.nan)
    r['speed_confirm_decision'] = np.full(384,-1,dtype=np.int32)
    for j in np.flatnonzero(eligible):
        i,k = int(a[j]),int(b[j])
        check(50<=i and i+11<=k<=525 and (u[i:k,j]==0.).all() and (u[i-50:i,j]>0.).all()
              and (u[k:k+75,j]>0.).all() and (x['cue'][k:k+8,j]==1.).all(),'invalid stop cue or speed')
        if not full[j]:
            continue
        check(np.isfinite(f[:,j]).all() and np.isfinite(path[:,j]).all(),'nonfinite completed trial')
        for stage,span,gate in [('pre',slice(i-50,i),'before'),('post',slice(k,k+50),'progress')]:
            total = u[span,j].sum()
            travelled = f[span,j].sum()
            along = path[span,j].sum()
            r[stage+'_command_m'][j] = .02*total
            r[stage+'_projected_m'][j] = .02*travelled
            r[stage+'_position_m'][j] = along
            r[stage+'_side_m'][j] = lateral[span,j].sum()
            r[stage+'_fraction'][j] = travelled/total
            r[stage+'_position'][j] = along>=.01*total
            r[gate][j] = travelled>=.5*total
        r['original_stop'][j] = sustained(speed[i:k,j]<=.05)>=0
        r['settled'][j] = np.all(speed[k-11:k,j]<=.05)
        r['speed_confirm_decision'][j] = sustained(f[k:k+75,j]>=.8*u[k:k+75,j])
        r['speed'][j] = r['speed_confirm_decision'][j]>=0
    r['original'] = r['original_stop'] & r['speed'] & r['progress']
    r['joint'] = r['before'] & r['settled'] & r['speed'] & r['progress']
    r['post_position_joint'] = r['pre_position'] & r['settled'] & r['speed'] & r['post_position']
    check(not np.any(r['joint'] & ~r['original']),'strict gate not subset of original')
    r.update(scheduled=eligible,full=full,first=first,reason=why,stop_index=a,restart_index=b,groups=x['groups'])
    return r


def report(r,mask):
    use = mask&r['scheduled']
    available = use&r['full']
    def cross(x,y):
        a,b = r[x],r[y]
        return {str(i)+str(j):int(np.sum(available&(a==i)&(b==j))) for i in range(2) for j in range(2)}
    def median(name):
        return float(np.median(r[name][available])) if available.any() else None
    counts = {name:int((r[name]&use).sum()) for name in (
        'before','settled','speed','progress','original_stop','original','joint',
        'pre_position','post_position','post_position_joint')}
    medians = {k:median(k) for k in r if k.endswith(('_m','_fraction'))}
    reasons = {label:int(np.sum(use&((r['reason']&bit)!=0))) for label,bit in
               [('fall',1),('joint_range',2),('nonfinite',4)]}
    return dict(cases=int(mask.sum()),scheduled=int(use.sum()),completed=int(available.sum()),
                failed=int((use&~r['full']).sum()),failure_bits=reasons,counts=counts,median=medians,
                original_less_joint=counts['original']-counts['joint'],
                stop_without_entry=int((available&r['original_stop']&~r['before']).sum()),
                admitted_entry_and_settled=int((available&r['before']&r['settled']).sum()),
                speed_progress_cross=cross('speed','progress'),before_settled_cross=cross('before','settled'),
                integrated_position_cross=cross('progress','post_position'))


def run(tag,rev):
    check(tag in load_plan() and os.getenv('W61_SLOTS'),'unregistered worker')
    item = prior(tag)
    ticket = POOL/(item+'.json')
    t = read(ticket)
    check(t['state']=='ended' and t['exit_code']==0 and t['runtime']==str(TRAIN) and t['job']==item
          and t['command'][1:]==['-B','-u','-m','p03.cmd_eval',*tag.split('-'),'--train-root',str(TRAIN)],'source lease')
    p = TRAIN/'work/p03'/item
    original = read(p/'summary.json')
    if tag!=PILOT:
        s = series_state()[item]
        check(s['state']=='done' and s['lease_sha']==sha(ticket) and s['sha256']==sha(p/'summary.json'),'series provenance')
    arm,seed,step = tag.split('-')
    check(original['ok'] and original['id']==item and original['source_files']['source']==E09
          and original['arm']==arm and original['seed']==int(seed) and original['checkpoint_update']==int(step)
          and original['requested']==768 and original['updates']==0 and original['pilot']==(tag==PILOT),'assessment record')
    out = ROOT/'work/p03'/key(tag)
    out.mkdir(exist_ok=False)
    panels = {}
    for panel in ('legacy','commands'):
        f = p/(panel+'.npz')
        meta = original['panels'][panel]
        h = sha(f)
        check(meta['artifact_sha256']==h and meta['requested']==384,'artifact digest')
        if panel=='commands' and tag==PILOT:
            check(h==PILOT_HASH,'pilot matrix identity')
        with np.load(f,allow_pickle=False) as z:
            complete = int((z['first']==600).sum())
            check(complete==meta['completed'] and np.array_equal(z['first']==600,z['reason']==0),'assessment denominator')
            panels[panel] = dict(source=str(f),sha256=h,scheduled=384,completed=complete,failed=384-complete)
            if panel=='commands':
                x = {k:z[k] for k in ('vel','pose','q0','request','omega','stop','restart','cue','first','reason','groups')}
    r = derive(x)
    groups = {}
    for i,name in enumerate(r['groups']):
        sub = report(r,np.arange(384)//32==i)
        old = original['panels']['commands']['summary'][str(name)]
        check(sub['scheduled']==old.get('attempts',0) and sub['counts']['original_stop']==old.get('stopped',0)
              and sub['counts']['original']==old.get('stop_and_restart',0),'original score disagreement')
        groups[str(name)] = sub
    total = report(r,np.ones(384,bool))
    if tag==PILOT:
        check(total['scheduled']==320 and total['counts']['before']==0 and total['counts']['speed']==0 and
              total['counts']['progress']==0 and total['counts']['original_stop']==320,'pilot anchor')
    archive = out/'cases.npz'
    np.savez_compressed(archive,**r)
    summary = dict(id=key(tag),source=rev,prior=item,lease_sha=sha(ticket),original_sha=sha(p/'summary.json'),
                   panels=panels,total=total,groups=groups,rule=RULE,cases_sha256=sha(archive),ok=True,
                   passed=False,new_physics=0,updates=0,**FLAGS)
    save(out/'summary.json',summary)
    print(json.dumps(dict(id=key(tag),total=total,ok=True,passed=False)),flush=True)


def inspect(tag,rows,rev):
    job = key(tag)
    ticket = POOL/(job+'.json')
    marker = ROOT/'work/p03'/(job+'.issued')
    folder = ROOT/'work/p03'/job
    if ticket.exists():
        t = read(ticket)
        check(t['job']==job and t['runtime']==str(ROOT) and t['command'][1:]==
              ['-B','-u','-m','p03.cmd_post','worker',tag],'foreign ticket')
        if t['state']!='ended':
            check((Path('/proc')/str(t['owner_pid'])).is_dir(),'orphaned ticket')
            return dict(state=t['state'],pid=t.get('pid'))
        if t['exit_code']:
            return dict(state='technical_failure',exit_code=t['exit_code'])
        f = folder/'summary.json'
        s = read(f)
        check(s['source']==rev and s['id']==job and s['ok'] and s['cases_sha256']==sha(folder/'cases.npz'),'worker proof')
        return dict(state='done',result=str(f),sha256=sha(f),total=s['total'],panels=s['panels'])
    if marker.exists() or folder.exists():
        return dict(state='reconcile',error='existing issue with no ticket')
    if tag!=PILOT:
        pred = rows[prior(tag)]
        if pred['state']=='blocked':
            return dict(state='blocked',reason=pred.get('reason'))
        if pred['state']=='reconcile':
            return dict(state='reconcile',reason=pred.get('reason'))
        if pred['state']!='done':
            return dict(state='pending',predecessor=pred['state'])
    source = POOL/(prior(tag)+'.json')
    if not source.exists():
        return dict(state='unissued',reason='missing predecessor ticket')
    t = read(source)
    if t['state']!='ended':
        return dict(state='pending',predecessor=t['state'])
    if t['exit_code']:
        return dict(state='technical_failure',reason='predecessor failed',exit_code=t['exit_code'])
    return dict(state='ready')


def serve(rev):
    check(not os.getenv('W61_SLOTS') and os.getenv('TMUX'),'start outside lease in tmux')
    OUT.mkdir(parents=True,exist_ok=True)
    lock = (OUT/'lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    ids = load_plan()
    meta = dict(source=rev,series=SERIES,plan_sha=PLAN_SHA,rule=RULE,
                jobs={key(tag):prior(tag) for tag in ids},**FLAGS)
    if (OUT/'plan.json').exists():
        check(read(OUT/'plan.json')==meta,'plan drift')
    else:
        save(OUT/'plan.json',meta)
    file = OUT/'status.json'
    state = read(file) if file.exists() else dict(source=rev,planned=len(ids),rows={},**FLAGS)
    check(state['source']==rev,'supervisor identity')
    while True:
        rows = series_state()
        launch = None
        for tag in ids:
            k = key(tag)
            prev = state['rows'].get(k,{})
            if prev.get('state') in END:
                continue
            try:
                item = inspect(tag,rows,rev)
                if prev.get('state')=='submitted' and item['state']=='ready':
                    item = dict(state='reconcile',reason='uncertain earlier dispatch')
            except Exception as exc:
                item = dict(state='reconcile',reason=type(exc).__name__+' '+str(exc)[:240])
            state['rows'][k] = item
            if item['state']=='ready' and launch is None:
                launch = tag
        counts = Counter(v['state'] for v in state['rows'].values())
        state.update(at=time.time(),counts=dict(counts),done=counts['done'],
                     failures=[k for k,v in state['rows'].items() if v['state'] in END-{'done'}])
        save(file,state)
        if all(v['state'] in END for v in state['rows'].values()):
            save(OUT/'summary.json',dict(state,ok=counts['done']==len(ids),passed=False))
            return
        if launch is None:
            time.sleep(30)
            continue
        job = key(launch)
        state['rows'][job] = dict(state='submitted',at=time.time())
        save(file,state)
        try:
            code = sp.call(['bash','scripts/p03/launch.sh',job,'1','2','0','1','p03.cmd_post','worker',launch],
                           cwd=ROOT,env=dict(os.environ,P03_SHA=rev,CODEX_HOOK='0'))
            if code and not (POOL/(job+'.json')).exists():
                state['rows'][job] = dict(state='technical_failure',exit_code=code)
                save(file,state)
        except OSError as exc:
            state['rows'][job] = dict(state='technical_failure',reason=type(exc).__name__)
            save(file,state)


if __name__=='__main__':
    rev = sp.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('P03_SHA')==rev and
          ROOT.name=='MCP-RL-p03-'+rev[:12] and Path.cwd()==ROOT,'frozen P03 source')
    if sys.argv[1:]==['serve']:
        serve(rev)
    elif len(sys.argv)==3 and sys.argv[1]=='worker':
        run(sys.argv[2],rev)
    else:
        raise SystemExit('serve | worker <registered-id>')
