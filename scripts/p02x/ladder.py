"""Per-case qualification. Reuse only the three immutable W63 E60 identities."""
import os, sys, json, hashlib, subprocess
from pathlib import Path
from .resident import DATA,ROOT,read,put,head,FLAGS
from .storage import check
PRE=ROOT.parent/'MCP-RL-w63-next-runtime'
SOURCE='9db1ea32923c390385465524b73e2a00ace13ee8'
FIXED={
 'delay-bias-A':'83352bd21c555ac34f6e310d806f30efa4e63aff5c325afd50efb0e903cfb876',
 'delay-bias-B':'70995f8c58802b9cdc264be03e47f257129864e8dbab393121ea3321b4aa4815',
 'combined-A':'615f9c49bbf3b96990b8a7933e37ed43055bdb3fafb2b72946c2b390940df879'}
NEW={'bothGuard','portB','searchLost80','searchNative80','searchDelayed80','search80','biasguard','brake40','brake80','assist40','assist80','mirror','swap','bothmirror'}
JOBS=ROOT/'work/w63/jobs'

def sha(f):
    with Path(f).open('rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()

def baseline(series):
    check(series in FIXED and subprocess.check_output(['git','rev-parse','HEAD'],cwd=PRE,text=True).strip()==SOURCE,'runtime')
    dist,case=series.rsplit('-',1)
    d=PRE/'work/w63/jobs'/('next-bplus-bias-'+series.lower()+'-e60')
    r=read(d/'receipt.json'); c=read(d/'execution-contract.json')
    check(r['passed'] is True and r['stage']=='E60' and r['physics_steps']==300000 and
          r['disturbance']==dist and r['case']==case and r['source_commit']==SOURCE and
          sha(r['native_result'])==r['native_sha256']==FIXED[series] and
          sha(d/'execution-contract.json')==r['contract_sha256'],'E60 provenance')
    check(all(sha(ROOT/k)==v for k,v in c['w57_execution_sources'].items()),'frozen control sources changed')
    ep=Path(r['native_result']).parent
    idx=read(ep/'index.json')
    for level in ('E30','E60'):
        a,=[a for a in idx['attempts'] if a['evaluation_stage']['level']==level]
        check(a['case_key']==r['case_key'] and a['stage_status']=='passed' and a['qualification_usable'] and
              read(ep/(a['attempt']+'-resolved.json'))['workers']==1,'predecessor index')
    return r,c,ep,idx

def preflight():
    rows={}
    for k in FIXED:
        r,c,ep,idx=baseline(k)
        rows[k]=dict(native_sha256=r['native_sha256'],contract_sha256=r['contract_sha256'],
                     build=r['build'],case_key=r['case_key'],actor=c['w63']['parent_actor_sha256'],
                     torch_device=c['resources']['torch_device'],predecessor='E60')
    return dict(ok=True,passed=True,source=SOURCE,rows=rows,physics_steps=0)

def prepare(series):
    r,c,ep,idx=baseline(series)
    dst=ROOT/'work/w63/d-original'/(r['build']+'-'+r['case'].lower())/'episodes'
    dst.mkdir(parents=True,exist_ok=False)
    # Only reconstruct immutable, compact predecessor evidence in the new index.
    for a in idx['attempts']:
        for suffix in ('.json','-resolved.json'):
            p=ep/(a['attempt']+suffix)
            (dst/p.name).symlink_to(p)
    put(dst/'index.json',idx)
    prior=JOBS/r['job']
    prior.mkdir(parents=True,exist_ok=False)
    (prior/'receipt.json').symlink_to(PRE/'work/w63/jobs'/r['job']/'receipt.json')
    return r,c

def diagnostics(raw,ref):
    import numpy as np
    import mujoco
    from w63.next.execution_gate import hard_rows
    z=np.load(raw/'trajectory.npz')
    m=mujoco.MjModel.from_binary_path(str(raw/'model.mjb'))
    cert=hard_rows(raw,m)
    q=z['qpos']; t=z['time']
    info=dict(hard=cert,min_z_m=float(q[:,2].min()),last_z_m=float(q[-1,2]),
              rear_duty_gap=float(np.mean(z['actual_grf'][:,2,2]>=1)-np.mean(z['actual_grf'][:,3,2]>=1)))
    if ref:
        old=np.load(Path(ref)/'trajectory.npz')
        n=min(len(q),len(old['qpos']))
        dx=np.flatnonzero(np.any(z['q_target'][:n]!=old['q_target'][:n],axis=1))
        info['first_command_change_s']=float(t[dx[0]]) if len(dx) else None
    frames=sorted((raw/'w55-f').glob('control-*.npz'))
    if frames:
        a=np.load(frames[-1])
        cap=np.where(a['active_wbc_contact'][-13:],a['w62_caps_N'][-13:],0.)
        if np.isnan(cap).any() or np.isneginf(cap).any():raise ValueError('invalid force boundary')
        info['tail_allowed_fz_N']=[[None if np.isposinf(v) else float(v) for v in row] for row in cap]
        info['tail_unbounded']=np.isposinf(cap).tolist()
        alarms=[]
        for f in frames:
            with np.load(f) as v:
                if 'p02_alarm' in v:
                    alarms.extend(v['time'][v['p02_alarm'].astype(bool)].tolist())
        info['first_alarm_s']=alarms[0] if alarms else None
        if alarms:
            info['alarm_observation_s']=alarms[0]-.002
        info['warning_ticks']=len(alarms)
    last=sorted(raw.glob('physical-*.npz'))[-1]
    with np.load(last) as packet:
        y=packet['physical'][-130:,32:42:3]
        info['tail_impulse_Ns']=(.0002*y.sum(0)).tolist()
        info['last_hold_impulse_Ns']=(.0002*y[-10:].sum(0)).tolist()
    info['recovery_t_z_y_x']=np.c_[t[-100:],q[-100:,2],q[-100:,1],q[-100:,0]].tolist()
    return info

def execute(series,level):
    from w63 import cd_qualify as native
    from w63.next.execution_run import BACKEND
    check(os.getenv('W61_SLOTS') and level in ('E30','E60','E300','E600'),'lease/stage')
    sys.path[:0]=[str(ROOT/'scripts/w63/next'),str(ROOT/'scripts/p02x')]
    original=native.read
    reference=None
    if series in FIXED:
        check(level in ('E300','E600'),'no original E30 reissue')
        if level=='E300': r,c=prepare(series)
        else: r,c,_,_=baseline(series)
        case,dist,method=r['case'],r['disturbance'],r['method']
        native.BACKEND=BACKEND
        def ident(m,d,a,s):
            return r['job'] if s=='E60' else 'p02x-'+series.lower()+'-'+s.lower()
        def inputs(p):
            v=original(p)
            if Path(p).name=='execution-contract.json' and 'w57_execution_sources' in v:
                check(sha(p)==c['w63']['source_W59_contract_sha256'],'W59 supplied parent')
                v['w57_execution_sources']=c['w57_execution_sources']
            return v
    else:
        check(series in NEW and level in ('E30','E60'),'new candidate begins at E30')
        case='B' if series=='portB' or series.startswith(('brake','assist','search')) else 'A'
        dist='delay-bias' if series=='biasguard' else 'combined'
        method='both' if case=='B' and series!='portB' else 'bias-port-v2'
        os.environ['P02_VARIANT']=series
        native.BACKEND='scripts/p02x/intervene.py'
        def ident(m,d,a,s): return 'p02x-'+series+'-'+s.lower()
        refpath=(ROOT.parent/'MCP-RL-w63/work/w63/jobs/d2-both-combined-b-e30' if case=='B'
                 else PRE/'work/w63/jobs'/('next-b2-bias-delay-bias-a-e30' if series=='biasguard' else 'next-b2-bias-combined-a-e30'))
        if series.startswith(('assist','search')):
            refpath=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6/work/w63/jobs'/('p02x-brake'+series[-2:]+'-e30')
        if series=='portB':
            refpath=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6/work/w63/jobs/p02x-brake80-e30'
        if series=='bothGuard':
            from .focus import refused
            refpath=refused()
        reference=read(refpath/'receipt.json')['raw']
        def inputs(p):
            v=original(p)
            if Path(p).name=='execution-contract.json' and 'w57_execution_sources' in v:
                for f in ('scripts/w63/cd_control.py','scripts/w63/next/execution_bias.py',
                          'scripts/w63/next/execution_limited.py','scripts/p02x/ladder.py','scripts/p02x/port.py',
                          'experiments/terrain_memory/p02x/'+series+'.json'):
                    v['w57_execution_sources'][f]=sha(ROOT/f)
                v['resources']['torch_device']='cpu'
            if Path(p).name=='d-dynamics.json' and series in ('mirror','bothmirror','bothGuard'):
                q=v['disturbances']['combined']
                q['load_offset_body_m'][1]*=-1
                u=q['position_bias_rad']
                q['position_bias_rad']=[(-1 if j%3==0 else 1)*u[j+3 if (j//3)%2==0 else j-3] for j in range(12)]
            return v
    if level=='E60':
        from .publish import ACK,key_for
        task='L7_regress_'+series
        state=read(DATA/'state.json')['tasks'][task]
        token=key_for(task,state)
        revision=read(ACK/(token+'.json'))['commit']
        path=f'results/terrain_memory/p02/{head()[:12]}/{task}-{token[:12]}.json'
        frozen=json.loads(subprocess.check_output(['git','show',revision+':'+path],cwd=ROOT))
        check(frozen['sha256']==state['sha256'] and frozen['source']==head() and frozen['result']['passed'] is True,
              'frozen candidate approval')
        proof=read(DATA/f'L7_regress_{series}.json')
        prior=read(JOBS/ident(method,dist,case,'E30')/'receipt.json')
        check(proof['passed'] and proof['frozen_source']==head() and prior['native_sha256']==proof['candidate_sha256'],
              'E30 regression mismatch')
    native.read=inputs
    native.job_id=ident
    name=ident(method,dist,case,level)
    folder=JOBS/name
    folder.mkdir(parents=True,exist_ok=False)
    put(folder/'dispatch.json',dict(job=name,source=head(),series=series,stage=level,**FLAGS))
    native.run(method,dist,case,level)
    x=read(folder/'receipt.json')
    if series in FIXED:check(x['case_key']==r['case_key'] and x['build']==r['build'],'original identity')
    check(x['physics_steps']>0 and sha(x['native_result'])==x['native_sha256'],'native evidence')
    result=read(Path(x['native_result']))
    trips=result.get('completed_round_trips')
    diagnostic=diagnostics(Path(x['raw']),reference) if level=='E30' else {}
    ok=bool(x['passed'] and (diagnostic.get('hard',{}).get('bad_ticks',0)==0)
            and (level=='E30' or trips>={'E60':1,'E300':5,'E600':10}[level]))
    return dict(ok=True,passed=ok,source=head(),controller_source=SOURCE if series in FIXED else head(),
        series=series,stage=level,job=name,completed_round_trips=trips,new_training_updates=0,**diagnostic,
        **{k:x[k] for k in ('physics_steps','physical_s','stage_status','reason','case_key','build','native_sha256','contract_sha256')})

def regress(series):
    import numpy as np
    check(series in NEW,'unregistered candidate')
    key=f'L7_{series}_E30'
    candidate=read(DATA/(key+'.json'))
    r=read(JOBS/candidate['job']/'receipt.json')
    refdir=(ROOT.parent/'MCP-RL-w63/work/w63/jobs/d2-both-combined-b-e30' if series.startswith(('brake','assist','search'))
          else PRE/'work/w63/jobs'/('next-b2-bias-delay-bias-a-e30' if series=='biasguard' else 'next-b2-bias-combined-a-e30'))
    if series.startswith(('assist','search')):
        refdir=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6/work/w63/jobs'/('p02x-brake'+series[-2:]+'-e30')
    if series=='portB':
        refdir=ROOT.parent/'MCP-RL-p02x-a6abc1fd87f6/work/w63/jobs/p02x-brake80-e30'
    if series=='bothGuard':
        from .focus import refused
        refdir=refused()
    ref=read(refdir/'receipt.json')
    for row in (r,ref):
        check(sha(row['native_result'])==row['native_sha256'] and row['disturbance']==('delay-bias' if series=='biasguard' else 'combined') and
              row['stage']=='E30' and row['case']==r['case'],'E30 aligned condition')
    old=read(refdir/'execution-contract.json');new=read(JOBS/r['job']/'execution-contract.json')
    common=all(old['w63'][k]==new['w63'][k] for k in ('parent_actor_sha256','source_W59_contract_sha256'))
    if series in ('portB','searchLost80','bothGuard'):
        common=common and old['w63']['perturbation']==new['w63']['perturbation']
    safe=bool(candidate['hard']['bad_ticks']==0 and r['passed'] and r['physics_steps']==150000)
    diff=candidate['first_command_change_s']
    causal=diff is not None
    if series.startswith(('brake','assist','search')):
        alarm=candidate['first_alarm_s']
        causal=causal and alarm is not None and alarm-1.e-8<=diff<=ref['physical_s']
    witness={}
    if series=='bothGuard' and safe:
        from .focus import at_rejection
        witness=at_rejection(r)
        causal=witness['changed'] and witness['in_bounds'] and witness['accepted_past_rejection']
    return dict(ok=True,passed=bool(common and safe and causal),witness=witness,reference_sha256=ref['native_sha256'],
          candidate_sha256=r['native_sha256'],candidate_case=r['case_key'],frozen_source=head(),
          original_stage=ref['stage_status'],common_inputs=common,safe=safe,causal=causal,
          first_change_s=diff,hard_rows=candidate['hard']['rows'],simulations_reissued=0)

if __name__=='__main__':
    print(json.dumps(preflight() if sys.argv[1:] == ['check'] else regress(sys.argv[2]) if sys.argv[1]=='regress' else execute(*sys.argv[1:]),allow_nan=False))
