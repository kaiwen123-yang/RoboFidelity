"""Independent rigid test, no change to training draws or official metrics."""
import hashlib,json,os,sys,types
from pathlib import Path
import numpy as np
from p03 import cmd_eval as legacy
from p03.cmd_common import Plant,net,save,provenance,check_job,DT
from p03.cmd_stability import analyze
from p03.next_pool import ROOT,OUT,job,read,sha,check,lease,FLAGS,REV
from p03.cmd_post import TRAIN
from p02x.resident import PLAN
from p02x.storage import now
SEED=873291
ARMS=('track','recover','mirror','nocue','sync')
STREAMS=('phase','early','late','rate','begin')
def matrix(panel):
    check(panel=='factor','matrix')
    # One deterministic independent field stream for each item and variable.
    u=np.array([[np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,i,j]))).random()
                for j in range(5)] for i in range(16)])
    tasks=[(f'{mode}_{span*20}',span,lag,'none') for span in (20,50,100) for mode,lag in [('immediate',0),('delayed',30),('straight',None)]]
    tasks.extend([(key,50,0,key) for key in ('yaw','bias','load')])
    tasks=[(*task,sign) for task in tasks for sign in (1,-1)]
    n=len(tasks)*16
    names=[];cols={k:np.zeros((600,n)) for k in ('request','omega','cue','down_N','bias')}
    flags={k:np.zeros(n) for k in ('phases','yaw0','vy0')}
    a,b=np.zeros((2,n),dtype=int)
    for i,(key,length,lag,pert,sign) in enumerate(tasks):
        names.append(key+('_left' if sign==1 else '_right'))
        for h,(phase,early,late,rate,when) in enumerate(u):
            j=i*16+h
            start=170+int(40*when)
            end=start+length
            a[j],b[j]=start,end
            flags['phases'][j]=phase*2*np.pi+np.pi*(sign<0)
            cols['request'][:100,j]=.12+.13*early
            cols['request'][100:start,j]=.12+.13*late
            cols['request'][end:,j]=.12+.13*early
            cols['omega'][60:start,j]=sign*(.12+.2*rate)
            if lag is not None:cols['omega'][end+lag:end+lag+115,j]=-sign*(.12+.2*rate)
            cols['cue'][end:end+8,j]=1.
            if pert=='bias':cols['bias'][:,j]=sign*.010
            if pert=='yaw':flags['yaw0'][j]=np.deg2rad(5.*sign)
            if pert=='load':cols['down_N'][:,j]=6.
    check(n==384 and len(names)==24,'design')
    for j in range(n):
        ref=j%32
        stop=a[j]
        check(a[j]==a[ref] and flags['phases'][j]==flags['phases'][ref] and
              all(np.array_equal(cols[k][:stop,j],cols[k][:stop,ref]) for k in ('omega','request','cue')),'schedule')
    return dict(groups=np.asarray(names),stop=a,restart=b,**flags,**cols)
def check_pairs(x):
    # Physical causality: holding conditions are identical until the first release.
    # Different worlds on the same GPU can round differently. Report every gap.
    rows=[]
    for i in range(9):
        ref=3*(i//3)
        for other in sorted(set([0,ref])):
            if i==other:continue
            values=[]
            for a in range(i*32,i*32+32):
                b=other*32+(a%32)
                last=min(x['restart'][a],x['restart'][b])
                common=min(x['first'][a],x['first'][b],last)
                values.append(dict(full=bool(common==last),maximum={k:float(np.max(np.abs(x[k][:common,a]-x[k][:common,b]))) if common else None
                              for k in ('pose','vel','ctrl')}))
            rows.append(dict(left=other,right=i,pairs=values))
    return rows
def gaps(x):
    # Both instantaneous endpoints and adjacent 20ms travel are kept.
    values=[]
    for j,(a,b) in enumerate(zip(x['stop'],x['restart'])):
        if x['first'][j]<600:
            values.append(None);continue
        v=np.linalg.norm(x['vel'][b-11:b,j,:2],axis=1)
        q=x['pose'][b-11:b,j,:2].astype(float)
        delta=np.linalg.norm(np.diff(q,axis=0),axis=1)/.02
        values.append(dict(endpoint_over=bool(v.max()>.05),secant_over=bool(delta.max()>.05),
            displacement_m=float(np.linalg.norm(q[-1]-q[0])),endpoint_max=float(v.max()),secant_max=float(delta.max())))
    return values
def load_policy(kind,arm,seed,epoch):
    import torch
    check(kind in ('E09','E10') and epoch in (128,512) and seed in (7321,7322,7323),'matrix slot')
    if kind=='E09':check(arm in ARMS,'arm')
    else:check(arm in ('dwell','quiet','restart'),'arm')
    key=job(f'{kind}-{arm}-{seed}')
    t=lease(key)
    root=Path(t['runtime'])
    if kind=='E09':check(root==TRAIN,'E09 train binding')
    d=root/'work/p03'/key
    rows=[json.loads(s) for s in (d/'progress.jsonl').open('rb') if s.endswith(b'\n')]
    r,=[a for a in rows if a['update']==epoch]
    initial=read(d/'start.json')
    model=d/f'update-{epoch:06d}.pt'
    check(sha(model)==r['checkpoint']['sha256'] and r['optimizer_steps']==32*epoch and initial['optimizer_start']==0,'checkpoint')
    s=torch.load(model,weights_only=True,map_location='cpu')
    check(s['seed']==seed and s['update']==epoch and s['arm']==arm and s['initial_sha256']==initial['initial_sha256']
       and initial['source_files']['source']==r['source'] and root.name.endswith(r['source'][:12]),'identity')
    check(all(initial['source_files'][k]==provenance()[k] for k in ('common','rigid_sha','gpu')),'plant identity')
    return s,dict(training=key,initial_sha256=initial['initial_sha256'],schedule_sha256=initial['schedule_sha256'],
                   epoch=epoch,checkpoint=sha(model),arm=arm,seed=seed,kind=kind,source=REV,at=now(),updates=0,passed=False,**FLAGS)
def run(kind,arm,seed,epoch):
    import torch
    from p02x.rigid_train import qualification
    check(qualification()['passed'],'rigid')
    torch.set_num_threads(1)
    cfg=check_job('mirror',seed)
    weights,meta=load_policy(kind,arm,seed,epoch)
    out=OUT/job(f'{kind}factor-{arm}-{seed}-{epoch}')
    out.mkdir(exist_ok=False)
    save(out/'issued.json',meta)
    sim=Plant(384,cfg)
    actor=net(12)
    actor.load_state_dict(weights['actor'])
    actor.eval()
    # Private function namespace, preserve the original code and original matrix.
    replay=types.FunctionType(legacy.run_panel.__code__,dict(vars(legacy),matrix=matrix))
    row=replay(sim,actor,arm if kind=='E09' else 'mirror','factor',out)
    with np.load(out/'factor.npz') as z:x=dict(z)
    check(all(np.array_equal(x[k],v) for k,v in matrix('factor').items()),'matrix drift')
    r,stats=analyze(x)
    np.savez_compressed(out/'cases.npz',**r)
    save(out/'control-prefix.json',dict(pairs=check_pairs(x),endpoints=gaps(x)))
    brief=dict(meta,id=out.name,ok=True,stop=stats,metrics=row,case_sha=sha(out/'cases.npz'),prefix_sha=sha(out/'control-prefix.json'),
          design='18 cells 16 matched draws each. Turn starts on release, 600ms later or never. Each turn lasts 115 frames. Six separate yaw/bias/load cells share immediate 1s commands. Same phase within direction. No training selection.',
          caveat='E09 and matched E10 training draws reuse some cross-field keys across seeds. Independent test field streams. Repeated cases are not independent training seeds.',
          matrix_seed=SEED,physics_steps=row['physics_steps'])
    save(out/'summary.json',brief)
    print(json.dumps(stats['total']['counts']))
if __name__=='__main__':
    run(*sys.argv[1:3],*map(int,sys.argv[3:]))
