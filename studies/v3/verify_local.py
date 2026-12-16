"""Check retained local results without Torch, GPU or network. Run Python -B."""
import json,statistics as st,hashlib
from pathlib import Path
from collections import Counter
root=Path(__file__).resolve().parent
assert __debug__
def load(name):return json.loads((root/name).read_text(encoding='utf-8-sig'))
def key(p):return p.stem.split('-',1)[1].removesuffix('-512')
fixed=['4.0.0-v3','4.1.0-all','4.1.0-both','4.1.0-constraints']
trace={};versions=set()
for p in sorted(root.glob('probe-*.json')):
    a=load(p.name)
    versions.add((a['inputs'],a['cpu_sha']))
    assert [r['nworld'] for r in a['groups']]==[512,2048,4096]
    assert all(st.median(r['times_s'])==r['median_s'] for r in a['groups'])
    rows=[v for r in a['groups'] for v in r['rows']]
    assert len(rows)==14
    for v in rows:
        assert (v['trace']==rows[0]['trace'])==(v['solo']['all'][1]==0)
    traces={v['trace'] for v in rows}
    assert (len(traces)==1)==(key(p) in fixed)
    trace[key(p)]=traces
    print('physics',key(p),len(traces),[round(r['median_s']*1000,3)for r in a['groups']])
assert len(trace)==8 and len(versions)==1
assert trace[fixed[1]]==trace[fixed[2]]==trace[fixed[3]]!=trace[fixed[0]]
for tier,count in [('ppo',7),('reset',3)]:
    d={};init=set()
    for p in sorted(root.glob(tier+'-*.json')):
        a=load(p.name); rows=a['rows']
        assert len(rows)==(5 if tier=='ppo' else 2)
        assert len(a['shapes'])==24 and a['shapes']['gradient']==[32,60607]
        for z in rows:
            init.add((z['start'],z['qv'],z['plan']))
            assert (z['record_sha']==rows[0]['record_sha'])==all(q[1]==0 for q in z['versus_first'].values())
            if tier=='reset':
                assert z['serial_curve'][-1]==z['totals']['partial']==144
                assert len(z['parameters_by_round'])==12
        unique={json.dumps({f:z[f] for f in ['record_sha','state','actor_hash','totals']+(['certified','parameters_by_round'] if tier=='reset' else [])},sort_keys=True)for z in rows}
        assert (len(unique)==1)==(key(p)in fixed)
        d[key(p)]=unique
        print(tier,key(p),'signatures',len(unique),'actors',len({r['actor_hash']for r in rows}))
    assert len(d)==count and len(init)==1
    assert d[fixed[1]]==d[fixed[3]]!=d[fixed[0]]
    if tier=='ppo':assert d[fixed[1]]==d[fixed[2]]
t=load('paired_timing.json')
for n,a in t['results'].items():
    assert len(a['blocks'])==8
    assert all(Counter(r[j]['flag'] for r in a['blocks'])=={0:2,2:2,3:2,7:2} for j in range(4))
    hashes=Counter(v['endpoint']for row in a['blocks']for v in row if v['flag'] in (2,3,7))
    assert max(hashes.values())==24
    print('timing',n,{k:round(v,3)for k,v in a['median_ms'].items()})
    for field in ['ratio_7_over_2','ratio_2_over_0']:
        x=a[field];print(field,*[round(f(x),4)for f in (min,st.median,max)])
z=load('intervention-4.1.0.json')
for k,v in z['comparisons'].items():
    assert all(not v[q][1] for q in ('q','v','force','obs','ctrl','raw','perm','cuda_rng'))
    if k=='AA-AA2':assert all(not r[1] for r in v.values())
    print(k,{i:(m[0],m[1],round(m[2],9)) for i,m in v.items() if m[1]})
for name,entry in load('cpu_resume.json').items():
    group=entry['data']
    assert len(group)==36 and sum(t['steps'] for t in group)==1254
    assert all(t['full_state_replay_exact'] for t in group)
    assert sum(t['first_qv_diff'] is not None for t in group)==entry['failed_no_warmstart']
    print(name,entry['failed_no_warmstart'],entry['failed_first_step'])
print('OK')
