"""Validate the compact P08 V3 results without a GPU or network."""
from pathlib import Path
import hashlib,json


BASE=Path(__file__).resolve().parents[2]/'results/terrain_memory/p08/acceleration_v3'

def read(key):
    return json.loads((BASE/(key+'.json')).read_bytes())

def check(condition,why):
    if not condition:raise ValueError(why)

def validate():
    for seed in (8181,8182):
        first=read(f'first-{seed}-fixed')
        check(first['steps']==100 and not first['first'],'one substep replay')
        check(read(f'first-{seed}-stock')['first']['v']['tick']==1,'baseline discrepancy')
        for which in ('aa','ab'):
            v=read('raw-fixed')[str(seed)][which]
            check(all(r['changed']==0 for r in v.values()),'open-loop disagreement')
    for seed in range(8311,8317):
        r=read(f'cross-{seed}')
        check(r['seed']==seed and len(r['fields'])==17 and r['lanes']==4
              and len(r['results'])==4 and r['steps']==24 and r['exact']
              and r['warnings']==[0]*6,'coverage')
        for v in r['results']:
            check(v['exact'] and not v['differences'] and
                  v['solo']==v['batch']==v['reversed_batch'] and len(v['solo'])==64,'reordering')
    check(read('edge-fixed')['results']==read('edge-fused')['results'] and read('edge-fused')['exact'],
          'additional fused width control')
    for seed in (8011,8012):
        r=read(f'fixed_{seed}')
        check(r['exact'] and r['passed'] and r['seed']==seed and r['stop_cases']==320
              and r['unique_per_actor']==384 and len(r['clocks'])==5,'cohort')
        check(r['clocks'][-1]['lane_order']==(['coupled','peak']if seed==8011 else ['peak','coupled']),'slots')
        for m in r['models'].values():
            check(m['case_exact'] and not m['violations'] and len(set(m['hashes'].values()))==1,'cases')
            if 'reference' in m:
                b=json.dumps(m['reference'],sort_keys=True,allow_nan=False).encode()
                check(hashlib.sha256(b).hexdigest()==m['hashes']['a'],'retained reference')
            for k in ('aa','ab','a2b'):
                x=m[k]
                check(not x['strict']['changed'] and x['end_clock_changes']==x['swap_count_changes']==0
                      and x['warning']['a']==x['warning']['b']==0,'closed comparison')
    check(read('cpu_solver')['passed'] and read('cpu_order')['passed'],'CPU regression')
    fixture=read('cuda_fixture')['comparisons']
    check(set(fixture)=={'1','2','4'} and all(v['audit_fields']==24 for v in fixture.values()),'fixture')
    for n in (512,2048):
        r=read(f'solver_bench_{n}')
        check(len(r['runs'])==14 and [t['mode'] for t in r['runs']]==[t['mode']for t in r['runs'][::-1]],'order')
        check(all(t['hash']==r['runs'][0]['hash'] and not t['differences'] for t in r['runs']
                  if t['mode']!='stock'),'solver variant changed output')
    r=read('train_bench')
    for tag,t in r['train'].items():
        rows=[row for batch in t['samples'] for row in batch['rows']]
        check(r['seeds']==[v['seed']for v in rows] and len(rows)==4 and
              all(v['actions']==131072 and v['state']['update']==8 for v in rows),'training clocks')
        if tag in ('fixed-shared','fixed-eager'):
            check(len(r['tests'][tag])==4 and all(v['exact'] for v in r['tests'][tag]),'checkpoint')
    mixed=read('mixed')
    check(mixed['updates']==12 and mixed['distinct']==4 and mixed['exact']
          and not any(mixed['differences'].values()),'mixed training')
    for arm,row in mixed['training']['combined'].items():
        base=mixed['training']['a' if arm in ('coupled','peak') else 'b'][arm]
        check(row==base and row['totals']['partial']>0 and row['policy_decisions']==196608,'reset '+arm)
    clock=read('clock')
    check(clock['steps']==len(clock['taps'])==480,'clock')
    cpu=read('ppo')['steady_mean']
    return dict(physics_percent=100*cpu['physics']/cpu['total_ms'],solver_percent=100*clock['solver_fraction'],
        speed={k:t['training_seconds']/r['train']['fixed-shared']['training_seconds']
               for k,t in r['train'].items() if k!='fixed-shared'},independent_seeds=r['seeds'],
        mixed_resets=sum(v['totals']['partial'] for v in mixed['training']['combined'].values()),
        production_qualified=False)

if __name__=='__main__':print(json.dumps(validate(),indent=2))
