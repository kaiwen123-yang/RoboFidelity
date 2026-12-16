"""Independent audit on Windows. Offline by default. --live only reads SSH text,
WSL records and public release metadata into memory. No remote Python or writes.
Outputs compact counts only. Run with -B, without -O. Local to this workspace.
"""
import json,hashlib,statistics as S,sys,os,subprocess as sp,math,itertools
from pathlib import Path
from collections import Counter, defaultdict
assert __debug__
repo=Path(__file__).resolve().parents[2]
res=repo/'results/terrain_memory/p08'
a=json.loads((res/'v3_paper/audit.json').read_bytes())
R=a['records']; T=a['totals']; source=a['source']
assert source=='3ae68421af29ebf2884a30bfa7b9813e993b8c2c'
labels=['native','fixed',*'ABCDEF']
def sha(b): return hashlib.sha256(b).hexdigest()
def typed(v):
    """v3_worker digest for JSON data only, including the digest-of-digests."""
    h=hashlib.sha256()
    def field(s):
        b=s.encode()
        h.update(len(b).to_bytes(8,'big')+b)
    def add(x):
        if isinstance(x,dict):
            field('map:'+str(len(x)))
            for k in sorted(x,key=str):add(k);add(x[k])
        elif isinstance(x,list):
            field('list'+str(len(x)))
            for elem in x:add(elem)
        else:field(json.dumps(x,allow_nan=False,sort_keys=True))
    add(v)
    return h.hexdigest()
def loghash(hist):
    drop=set('id at elapsed_s last_update_s decisions_s checkpoint torch_peak_mib reserved source'.split())
    return typed([{k:v for k,v in row.items() if k not in drop} for row in hist])
def counts(x):return dict(Counter(x))
def unique(vals):return len(set(vals))
def pct(x,p):return sorted(x)[math.ceil(p*len(x))-1]
def stats(x):
    return [min(x),S.median(x),max(x)]
def disk(f):return json.loads((res/f).read_bytes())
def offline():
    o=dict(audit_sha256=sha((res/'v3_paper/audit.json').read_bytes()),layouts={})
    for k in labels:
        t=T[k]; group=R[k]; p=t['workers'];w=t['lanes']
        cells=sorted((r['wave'],r['rank'],r['lane'],int(s)) for s,rr in group.items() for r in rr)
        seeds=list(range(8111,8135))
        seq=seeds+seeds[7:]+seeds[:7]
        assert cells==[(i//(p*w),i//w%p,i%w,v) for i,v in enumerate(seq)]
        a1=48*7*16384; a2=48*8*16384
        assert math.isclose(a1/sum(7*16384*w*p/v for v in t['per_wave']),t['steady_rate'])
        pair=list(group.values())
        o['layouts'][k]=dict(rates=stats(t['per_wave']),steady=t['steady_s'],inclusive=t['wall_s'],
            residual=t['wall_s']-t['steady_s'],average_wave_s=t['wall_s']/t['waves'],
            isolated_lane_equiv_rate=t['steady_rate']/(p*w),mib=t['peak_mib'],gpu=t['mean_gpu_pct'],
            cpu=t['mean_cpu'],min_overlap=t['minimum_overlap'],events=t['events'],
            same_local_slot=sum(u['lane']==v['lane'] for u,v in pair),
            same_rank=sum(u['rank']==v['rank'] for u,v in pair),
            same_peer_set=sum(sorted(u['peers'])==sorted(v['peers']) for u,v in pair),
            repeated_actor_diff=sum(u['actor']!=v['actor'] for u,v in pair))
    o['seed_exposure']={}
    for s in R['fixed']:
        g=[r for k in labels[1:] for r in R[k][s]]
        assert all(unique(i[f] for i in g)==1 for f in ['actor','log','state','initial','schedule'])
        o['seed_exposure'][s]=dict(distinct_neighbors=len({j for row in g for j in row['peers']}),
            distinct_tuples=unique((r['lane'],tuple(r['peers'])) for r in g),
            lanes4=sorted({r['lane'] for r in g if len(r['peers'])==3}),
            lanes8=sorted({r['lane'] for r in g if len(r['peers'])==7}))
    o['pair_coverage']={}
    for name,ks in [('4','ABCD'),('8','EF'),('both','ABCDEF')]:
        pairs={tuple(sorted((int(s),p))) for k in ks for s,rr in R[k].items() for r in rr for p in r['peers']}
        slots=Counter();partners=Counter()
        for s in R['fixed']:
            g={(r['lane'],tuple(r['peers'])) for k in ks for r in R[k][s]}
            for l,v in g:slots[l]+=1;partners[tuple(sorted(v))]+=1
        o['pair_coverage'][name]=dict(edges=len(pairs),of=math.comb(24,2),slots=dict(slots))
    o['fixed_to_native_actor_diff']=sum(r['actor']!=R['fixed'][s][0]['actor'] for s,rr in R['native'].items() for r in rr)
    o['gains']={k:{v:T[i][v]/T[j][v] for v in ['steady_rate','inclusive_rate']} for k,i,j in
                   [('fixed/native','fixed','native'),('F/fixed','F','fixed'),('A/fixed','A','fixed'),('E/B','E','B'),('F/C','F','C'),('D/A','D','A'),('F/native','F','native')]}
    o['seed_independent_iid_hypothetical_one_sided_upper95']=1-.05**(1/24)
    return o
def command(args,script=''):
    x=sp.run(args,input=script.encode(),capture_output=True,env=dict(os.environ,CODEX_HOOK='0'),check=False)
    if x.returncode:raise RuntimeError(str(x.returncode)+' '+x.stderr.decode(errors='replace')[-800:])
    return x.stdout
prefix="""set -eu
export CODEX_HOOK=0
cd /root/autodl-tmp/MCP-RL-p04-3ae68421af29/work/p04/P08-v3-study
pool=/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs
pub=/root/autodl-tmp/P04-release-20261212-d57
show(){ for f in "$@"; do if test -f "$f"; then printf '%s\\0' "$f"; cat -- "$f"; printf '\\0'; fi; done; }
"""
def raw(script,local=False):
    if local:
        args=['wsl.exe','-d','Ubuntu-22.04','--','bash','-s']
        pre=prefix.split('cd /root')[0]+prefix[prefix.index('show()'):]+'cd "$HOME/.cache/mcp-p08-v3-20261216"\n'
    else:
        args=['ssh','-C','-T','-o','BatchMode=yes','-o','ConnectTimeout=12',os.environ['RF_LEGACY_SSH_HOST'],'export CODEX_HOOK=0; bash -s']
        pre=prefix
    buf=command(args,pre+script+'\n').split(b'\0')
    assert buf[-1]==b''
    return {k.decode():v for k,v in zip(buf[::2],buf[1::2])}
def releases():
    doc=json.loads(command(['gh','api','repos/kaiwen123-yang/MCP-RL/releases/tags/p04-dev-3ae68421af29']))
    return {r['name']:r for r in doc['assets']}
def live():
    b=raw("""show ../P04-dev-P8-v3-rate-*/wave-*/wave.json
show ../P04-dev-P8-v3-rate-*/wave-*/worker-*/lane-*/start.json
show ../P04-dev-P8-v3-rate-*/wave-*/worker-*/lane-*/progress.jsonl
show ../P04-dev-P8-v3-rate-*/wave-*/worker-*/rank.json
show ../P04-dev-P8-speed-check-03/bench.json ../P04-dev-P8-v3-eight/mixed.json ../P04-dev-P8-speed-check-03/mixed.json
""")
    rec=defaultdict(dict); states=set(); dr=defaultdict(set); timings={}; logs={}; pilots=defaultdict(set)
    for k in labels:
        a0='../P04-dev-P8-v3-rate-'+k+'/'
        waves=[];samp=0;lags=[]; nrank=0
        for i in range(T[k]['waves']):
            folder=a0+f'wave-{i:02d}/'
            wave=json.loads(b[folder+'wave.json']);waves.append(wave)
            ranks=[json.loads(b[folder+f'worker-{j}/rank.json']) for j in range(wave['processes'])]
            nrank+=len(ranks)
            assert all(r['pid']==pid and r['source']==source for r,pid in zip(ranks,wave['workers']))
            end=max(r['clock']['last'] for r in ranks)
            lags.append(end-min(r['clock']['last'] for r in ranks))
            assert math.isclose(end-ranks[0]['clock']['release'],wave['steady_s'])
            assert wave['exact_occupancy'] and wave['checkpoint_readback']
            samp+=wave['steady_gpu_samples']
            for a1 in wave['records']:
                path=a0+a1['path']+'/'
                start=json.loads(b[path+'start.json'])
                hist=[json.loads(s) for s in b[path+'progress.jsonl'].splitlines()]
                assert len(hist)==8 and all(e['update']==j and e['optimizer_steps']==j*32 and e['physics_steps']==j*1638400 for j,e in enumerate(hist,1))
                s=str(a1['seed']);rank=int(a1['path'].split('/')[1].split('-')[1]);lane=int(a1['directory'].split('-')[1])
                assert a1['arm']=='coupled' and all(e['source']==source for e in hist)
                item,=[r for r in R[k][s] if (r['wave'],r['lane'],r['rank'])==(i,lane,rank)]
                assert item['state']==a1['hash'] and item['actor']==a1['actor_hash'] and item['log']==a1['state']['log']
                assert loghash(hist)==item['log'] and typed(a1['state'])==item['state']
                assert item['initial']==start['initial_sha256']==a1['state']['initial']
                assert item['schedule']==start['schedule_sha256']==a1['state']['schedule']
                assert a1['steps']==256 and a1['updates']==8 and a1['physics']==13107200
                states.add(start['initial_state_sha256']);dr[k].add(start['driver']);pilots[k].add(start['pilot'])
                rec[k].setdefault(s,[]).append(a1);logs.setdefault((k,s),[]).append(hist)
        assert math.isclose(sum(w['wall_s'] for w in waves),T[k]['wall_s'])
        timings[k]=dict(waves=len(waves),workers=nrank,samples=samp,finish_lag_s=stats(lags),
                        drivers=sorted(dr[k]),pilot=sorted(pilots[k]))
    fields=['actor','critic','aux','logstd','optimizer','rng','cuda_rng','episode_serial','previous_gyro']
    keys=['mean_reward','speed_mae','grad_norm','actor_loss','critic_loss','auxiliary_loss','actor_delta']
    def cp(group):
        return {i:{f:sum(len({r['state']['states'][i][f] for r in g})>1 for g in group) for f in fields} for i in ['1','8']}
    def ld(pairs):
        return {key:dict(first_mismatch=counts(next((j for j,(u,v) in enumerate(zip(a2,b2),1) if u[key]!=v[key]),0) for a2,b2 in pairs),
                         first_abs_min_median_max=stats([abs(a2[0][key]-b2[0][key]) for a2,b2 in pairs]),
                         last_abs_min_median_max=stats([abs(a2[-1][key]-b2[-1][key]) for a2,b2 in pairs])) for key in keys}
    seeds=list(rec['fixed'])
    fixed=[[r for k in labels[1:] for r in rec[k][s]] for s in seeds]
    old=[rec['native'][s] for s in seeds]
    data=dict(qv=sorted(states),timing=timings,raw_logs=sum(len(g) for h in logs.values() for g in h),
              old_cp=cp(old),ordered_cp=cp(fixed),old_progress=ld([logs['native',s] for s in seeds]),
              warning_counts_by_seed={s:[r['totals']['warn_linesearch'] for r in rec['fixed'][s]] for s in seeds if rec['fixed'][s][0]['totals']['warn_linesearch']},
              old_vs_new_cp=cp([o0+f[:1] for o0,f in zip(old,fixed)]))
    for k0,entry in [('fixed','fixed-processes'),('native','stock-processes')]:
        local=disk('acceleration_v3/train_bench.json')['train'][entry]['samples']
        rows=[r for samp in local for r in samp['rows']]
        data['cross_'+k0]={str(r['seed']):dict(initial_match=r['state']['initial']==R[k0][str(r['seed'])][0]['initial'],
              plan_match=r['state']['schedule']==R[k0][str(r['seed'])][0]['schedule'],
              actor_match_either=any(r['actor']==z['actor'] for z in R[k0][str(r['seed'])]),
              first_mae_abs_delta=abs(r['mae'][0]-logs[k0,str(r['seed'])][0][0]['speed_mae'])) for r in rows}
    bench=json.loads(b['../P04-dev-P8-speed-check-03/bench.json'])
    data['matched_four']={k:{key:v for key,v in row.items() if key.endswith('_seconds')} for k,row in bench['train'].items()}
    data['bench_gate']={k:sum(int(t['exact']) for t in z) for k,z in bench['tests'].items()}
    for key in ['P04-dev-P8-speed-check-03','P04-dev-P8-v3-eight']:
        mix=json.loads(b['../'+key+'/mixed.json'])
        data[key]=dict(exact=mix['exact'],distinct=mix['distinct'],updates=mix['updates'],
              totals={k:sum(t['totals'][k] for t in mix['training']['combined'].values()) for k in ('partial','complete','falls','warn_linesearch','warn_solver','warn_other')})
    ws=raw("show smoke-rate-*/wave-*/wave.json smoke-rate-*/wave-*/worker-*/lane-*/start.json",True)
    for path,z in ws.items():
        if not path.endswith('wave.json'):continue
        label=path.split('/')[0].split('-')[-1]
        anchors=[];local_cp=[]
        for row in json.loads(z)['records']:
            s=str(row['seed'])
            if s not in rec[label]:continue
            initial=json.loads(ws[path.split('/')[0]+'/'+row['path']+'/start.json'])
            anchor=rec[label][s][0]
            local_cp.append([anchor,row])
            anchors.append(dict(seed=s,qv=initial['initial_state_sha256'] in states,init=anchor['state']['initial']==row['state']['initial'],
                     schedule=anchor['state']['schedule']==row['state']['schedule'],actor=anchor['actor_hash']==row['actor_hash']))
        data['cross_wave_'+label]=dict(anchors=anchors,diff=cp(local_cp))
    return data
def status():
    b=raw("""show latest.json accepted/*.json intents/*.json complete.json
show "$pool"/P04-dev-P8-v3-*.json "$pool"/P04-dev-P8-speed-check-03.json
show ../P04-dev-P8-v3-*/result.json ../P04-dev-P8-speed-check-03/result.json
show "$pub"/complete/P04-dev-P8-v3-*.json "$pub"/complete/P04-dev-P8-speed-check-03.json
show "$pub"/proofs/P04-dev-P8-v3-*.tar.json "$pub"/proofs/P04-dev-P8-speed-check-03-*.tar.json
show ../P04-dev-P8-v3-{reference,long-F,long-A}/wave-00/worker-*/lane-*/live.json
show ../P04-dev-P8-v3-{reference,long-F,long-A}/wave-00/worker-*/lane-*/start.json
""")
    assets=releases()
    j=lambda k: json.loads(b[k])
    out=dict(latest=j('latest.json'),complete='complete.json' in b,verified={},pending=[],long={},panels={},current={})
    for path,v in b.items():
        if path.startswith('intents/'):
            s=Path(path).stem
            key=j(path)['id']
            t='/root/autodl-tmp/MCP-RL-w61-joint/work/w61/pool/jobs/'+key+'.json'
            if 'accepted/'+s+'.json' not in b:
                out['pending'].append([s,j(t)['state'] if t in b else 'intent'])
                continue
            a0=j('accepted/'+s+'.json')
            ticket=j(t)
            assert a0['source']==source and ticket['job']==key and ticket['state']=='ended' and ticket['exit_code']==0
            result='../'+key+'/result.json'
            assert sha(b[t])==a0['lease'] and sha(b[result])==a0['result']
            m=j(result)
            assert m['id']==key and m['source']==source
            pub='/root/autodl-tmp/P04-release-20261212-d57/'
            proof=pub+'complete/'+key+'.json'
            if proof in b:
                record=j(proof)
                assert record['source']==source and record['ticket_sha256']==a0['lease'] and record['job']==key
                for x in record['assets']:
                    assert j(pub+'proofs/'+x['name']+'.json')==x
                    remote=assets[x['name']]
                    assert remote['digest']=='sha256:'+x['sha256'] and remote['size']==x['size'] and remote['id']==x['id'] and remote['state']=='uploaded'
                out['verified'][s]=[x['id'] for x in record['assets']]
            else:out['pending'].append([s,'computed'])
            if s=='reference' or s.startswith('long-'):
                out['long'][s]={k:m.get(k) for k in ('metrics','comparison','status')}
            if s.startswith('panel-'):
                out['panels'][s]={k:m.get(k) for k in ('status','executions','bindings','scores')}
            if s=='summary':out['final']={k:m.get(k) for k in ('selected','status','issues','long_exact','scored','verified')}
        if path.endswith('/live.json'):
            row=j(path)
            out['current'][path.split('/')[1].removeprefix('P04-dev-P8-v3-')+'/'+path.split('/')[-2]]=[row.get('update'),row.get('optimizer_steps'),row.get('totals')]
    out['long_qv']=counts(j(p)['initial_state_sha256'] for p in b if p.endswith('/start.json'))
    out['anchors']={}
    for name in out['long']:
        run=j('../P04-dev-P8-v3-'+name+'/result.json')
        anchors={row['arm']:row for row in run.get('records',[]) if row['seed']==8013}
        if anchors:
            assert len(anchors)==4
            for arm,r in anchors.items():
                assert r['updates']==512 and r['steps']==16384 and r['physics']==838860800
                assert sorted(map(int,r['state']['states']))==[1,*range(64,513,64)]
                assert typed(r['state'])==r['hash']
            out['anchors'][name]={k:dict(signature=r['hash'],actor=r['actor_hash'],logs=r['state']['log'],
                                     totals=r['totals'],mean_reward=r['last_reward'],mae=r['last_mae']) for k,r in anchors.items()}
    for name in out['anchors']:
        if name=='reference':continue
        same=out['anchors'][name]==out['anchors']['reference']
        assert same==out['long'][name]['comparison']['exact']
    out['panel_executions']=sum(z.get('executions') or 0 for z in out['panels'].values())
    out['anchor_log_counts']={}
    if out['complete']:
        finished=j('complete.json')
        assert finished['source']==source and set(finished['stages'])==set(out['verified'])
        assert finished['releases']==out['verified'] and not finished['production']
        out['finished_at']=finished['at']
        out['anchor_log_counts']=check_logs(out['anchors'])
        for s,k in out['panels'].items():
            assert k['status']=='scored' and k['executions']==len(k['scores'])
            assert all(r['actor_source'] in k['scores'] for r in k['bindings'].values())
            assert len({z['matrix']for z in k['scores'].values()})==1
    return out
def check_logs(anchors):
    b=raw('show ../P04-dev-P8-v3-{reference,long-A,long-F}/wave-00/worker-*/lane-*-8013/progress.jsonl')
    counts={}
    for p,data in b.items():
        name=p.split('/')[1].removeprefix('P04-dev-P8-v3-')
        arm=p.split('/')[-2].split('-')[2]
        if name not in anchors:continue
        history=[json.loads(line) for line in data.splitlines()]
        assert len(history)==512 and loghash(history)==anchors[name][arm]['logs']
        assert all(r['update']==i and r['optimizer_steps']==32*i for i,r in enumerate(history,1))
        counts[name+'/'+arm]=len(history)
    assert len(counts)==4*len(anchors)
    return counts
if __name__=='__main__':
    if '--receipts-only' in sys.argv:
        print(json.dumps(status(),indent=2,ensure_ascii=False,allow_nan=False))
        sys.exit(0)
    out=offline()
    if '--live' in sys.argv:out['raw']=live()
    if '--status' in sys.argv:out['receipts']=status()
    print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))
