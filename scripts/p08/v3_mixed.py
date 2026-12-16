"""Real Go2 transitions across the first asynchronous truncations.
Pair controls without CUDA policy graphs vs a permuted four-lane replay.
"""
import gc,sys,time,json
from pathlib import Path
import torch
from p07.common import check,read,revision
from p08 import fast_vector,v3_many,v3_validate,v3_many_test

def run(folder,seed=8013,updates=12,*,eight=False):
    check(sys.flags.optimize==0 and seed==8013 and updates==12,'controlled comparison')
    folder=Path(folder);folder.mkdir()
    rec={};paths={};timing={}
    main=('coupled','peak','swap','band')
    other=tuple(k+'-8014'for k in reversed(main))
    specs={k:(k.split('-')[0],8014 if '-' in k else seed) for k in main+other}
    orders=[('a',main[:2]),('b',main[2:]),('combined',('band','coupled','peak','swap'))]
    if eight:
        orders=[('a',main),('b',other),('combined',tuple(x for i in (3,1,0,2)for x in (other[i],main[i])))]
    for label,arms in orders:
        places=[folder/(label+'-'+k)for k in arms]
        for path in places:path.mkdir()
        refs=[specs[k] for k in arms]
        gc.collect();torch.cuda.empty_cache();torch.cuda.synchronize()
        begin=time.perf_counter()
        with v3_validate.mode('fixed'):
            fn=fast_vector.train_many if len(arms)==2 else v3_many.train_many
            rows=fn(places,revision(),refs,updates,graph=False)
        torch.cuda.synchronize()
        timing[label]=time.perf_counter()-begin
        rec[label]={}
        for path,r,k in zip(places,rows,arms):
            check(r['optimizer_steps']==updates*32 and r['physics_steps']==updates*1638400,'update identity')
            check((r['actual_arm'],r['seed'])==specs[k] and r['totals']['partial']>0 and r['totals']['stop']>0,'coverage')
            rec[label][k]={n:r[n]for n in ('seed','actor_hash','totals','policy_decisions','initial_sha256','schedule_sha256')}
            paths[label,k]=path
        print('finished mixed',label,timing[label],flush=True)
    diffs={}
    for arm in rec['combined']:
        group='a' if arm in rec['a'] else 'b'
        a,b=paths[group,arm],paths['combined',arm]
        errors=[]
        for n in (1,updates):
            left,right=(torch.load(d/f'update-{n:06d}.pt',map_location='cpu',weights_only=True)for d in (a,b))
            for key in ('actor','critic','logstd','aux','optimizer','rng','cuda_rng',
                        'episode_serial','previous_gyro','initial_sha256','schedule_sha256'):
                try:v3_many_test.exact(left[key],right[key],key)
                except AssertionError as e:errors.append([n,str(e)])
        def logs(d):
            items=[json.loads(z)for z in (d/'progress.jsonl').read_text().splitlines()]
            for row in items:
                for k in ('checkpoint','elapsed_s','last_update_s','at','id','decisions_s','torch_peak_mib','reserved'):
                    row.pop(k,None)
            return items
        x,y=logs(a),logs(b)
        check(len(x)==len(y)==updates,'missing row')
        errors.extend([[i,k]for i,(l,r) in enumerate(zip(x,y),1)for k in l if r.get(k)!=l[k]])
        diffs[arm]=errors
    distinct=len(set(x['actor_hash']for x in rec['combined'].values()))
    return dict(seed=seed,updates=updates,training=rec,wall_s=timing,differences=diffs,distinct=distinct,
        exact=not any(diffs.values()) and distinct==len(rec['combined']),graph=read(paths['combined','band']/'v3.json'),
        scope='Twelve updates x 32 decisions x 512 worlds per policy. Two separate groups and one permuted batch. Four objectives per seed. Engineering only.')
