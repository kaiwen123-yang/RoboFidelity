"""Read-only verification of the retained results, standard library only.
Pass --raw in the WSL environment with --cache <folder> to check NPZ digests.
"""
import hashlib,json,math,sys,statistics as st,argparse,re
from pathlib import Path
from card_budget import estimate
assert __debug__
root=Path(__file__).resolve().parent
args=argparse.ArgumentParser()
args.add_argument('--raw',action='store_true')
args.add_argument('--cache',type=Path,default=root.parents[1]/'assets'/'panels')
opt=args.parse_args()
def read(name):return json.loads((root/(name+'.json')).read_text(encoding='utf8'))
def chk(x,b,tol=1e-8):
    assert math.isclose(x,b,abs_tol=tol,rel_tol=tol),(x,b)
def checkq(q,b):
    assert len(b)==10
    chk(q[2],st.median(b));chk(q[0],min(b));chk(q[-1],max(b))
for file,key in [('pilot','v1'),('aligned','sync'),('peak','check')]:
    z=read(file)
    assert z['input_ids']==list(range(0,64,2))
    if opt.raw:
        p=opt.cache/('sensitivity_'+key+'.npz')
        assert z['data_hash']==hashlib.sha256(p.read_bytes()).hexdigest()
    assert sum(z['test']['L']['switch_by_time'])==z['test']['L']['any_event']
    for name,m in z['methods'].items():
        b=m['blocks']
        assert sum(r[4] for r in b)==m['missed_events']
        for i in range(4):checkq(m[z['columns'][i]],[r[i] for r in b])
        if name=='project':chk(m['actor_rel'][2],0.)
    print(file,z['test']['L']['swap'],'swap disagreements, rel L2 %',
        [round(z['methods'][k]['actor_rel'][2]*100,3) for k in ['coarse','near_contact','physics_knn','signal_knn','score_knn']])
    if file=='pilot':continue
    mode='coupled' if file=='aligned' else 'peak'
    u=read('virtual_'+mode)
    c=read('robust_'+mode)
    assert c['mode']==u['mode']==mode
    for m in c['components'].values():
        for g in m.values():checkq(g['rel'],g['blocks'])
    chk(c['components']['L']['all']['rel'][2],z['methods']['coarse']['actor_rel'][2])
    for r,row in u['summary'].items():
        for k,s in row.items():
            if k!='random':
                for i in range(4):chk(s[i],st.median(b[r][k][i] for b in u['blocks']))
            if k in ['L','F','H','Q']:chk(s[0],c['all'][k][r]['rel'][2])
    for name,k in [('score_knn','score'),('signal_knn','td'),('physics_knn','velocity')]:
        chk(u['summary']['H'][k][0],z['methods'][name]['actor_rel'][2])
        chk(u['summary'][z['alt_reference']][k][0],z['alt_actor_rel'][name][2])
    print(mode,'virtual Adam actor displacement %',[(key,round(row['L'][1]*100,3),round(row['score'][1]*100,3))for key,row in u['summary'].items()])
c=read('robust_coupled')
assert [c['clock_control'][k]for k in ('Hq','Hv','obs','raw')]==[0,0,0,0]
assert c['clock_control']['Hsw']==121
assert estimate()['active_decisions']==754974720
assert estimate()['full_wave_equivalents']==estimate(seeds=8)['full_wave_equivalents']==30
for p in root.glob('*.md'):
    content=p.read_text(encoding='utf8')
    assert chr(65533) not in content
    for name in re.findall(r'\]\(([^)]+)\)',content):
        if not name.startswith(('https://','http://')):assert (p.parent/name.split('#')[0]).exists(),name
    assert content.count('~~~')%2==0
    assert re.sub(r'~~~.*?~~~','',content,flags=re.S).count('$')%2==0
    width=None
    for line in content.splitlines():
        if line.startswith('|'):
            if width is not None:assert width==line.count('|'),line
            width=line.count('|')
        else:width=None
print('OK. Local numbers and links verified. No training or remote access.')
