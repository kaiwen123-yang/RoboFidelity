"""Read-only P08 6/14/6 throughput analysis. Run next to width14.py on D57.
Rate primary: sum of completed steps divided by elapsed seconds per worker.
Exclude starts, warmup, and any round crossing the width boundaries.
"""
import json,statistics as st
from datetime import datetime
from width14 import D,J,P,Q,R,W,OLD,PROBES,REV,REG,read,sha,check,now

N=16384
ALL=OLD+list(PROBES)
PUB=R.parent/'P04-release-20261212-d57'
def ts(s):return datetime.fromisoformat(s).timestamp()
def stamp(t):return datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds')
def lines(file):return [json.loads(v) for v in file.read_bytes().splitlines(keepends=True) if v.endswith(b'\n')]
def trace(k):
    a=lines(W/k/'progress.jsonl')
    for i,r in enumerate(a,1):
        check(r['update']==i and r['id']==k and r['source']==REV and r['policy_decisions']==N*i
            and r['physics_steps']==100*N*i and r['optimizer_steps']==32*i and r['last_update_s']>0,k+' budget')
    return a

def measure(records):
    d=[b['elapsed_s']-a['elapsed_s']for a,b in records]
    check(d and min(d)>0,'empty or non-positive cycle')
    return dict(first=records[0][1]['update'],last=records[-1][1]['update'],n=len(d),
        total_s=sum(d),mean_s=st.mean(d),median_s=st.median(d),
        decisions_s=N*len(d)/sum(d),median_rate=N/st.median(d),cycle_s=d)

def summary(metrics):
    all_time=[v for r in metrics.values() for v in r['cycle_s']]
    return dict(agents=len(metrics),rounds=len(all_time),median_s=st.median(all_time),
            mean_s=st.mean(all_time),decisions_s=sum(r['decisions_s']for r in metrics.values()),
            median_rate=sum(r['median_rate']for r in metrics.values()),
            original_six_decisions_s=sum(metrics[k]['decisions_s']for k in OLD),worker=metrics)

def analyze():
    m=read(D/'manifest.json');s=read(Q/'status.json')
    check(m['controller']==sha(D/'width14.py') and m['probes']==PROBES and m['registry']==s['registry']==sha(Q/'plan.json')==REG
        and s['source']==m['source']==REV and not s['issues'],'owner or source')
    leases={k:read(J/(k+'.json'))for k in ALL}
    log={k:trace(k)for k in ALL}
    for k,t in leases.items():
        check(t['runtime']==str(R) and (W/(k+'.issued')).read_text().strip()==REV
              and t['job']==k and t['state'] in ('running','ended'),'lease')
    old_pid={k:leases[k]['pid']for k in OLD}
    check(all(m['control']['jobs'][k]['pid']==old_pid[k]for k in OLD),'incumbent changed')
    receipt={}
    for k,seed in PROBES.items():
        ticket=leases[k]
        check(ticket['state']=='ended' and ticket['exit_code']==0 and len(log[k])==8,'incomplete '+k)
        r=read(W/k/'result.json')
        ref=[read(W/('P04-dev-P8-g'+str(w)+'-'+k[-2:])/'result.json') for w in (4,6,8)]
        check(r['seed']==seed and r['status']=='probe' and r['training_complete'] and not r['blocked']
              and sha(W/k/'update-000008.pt')==r['checkpoint']['sha256'] and
              all(r['signature']==v['signature'] and v['seed']==seed for v in ref),'control mismatch')
        receipt[k]=dict(seed=seed,pid=ticket['pid'],start=ticket['started'],end=ticket['ended'],
                signature=r['signature'],result=sha(W/k/'result.json'),ticket=sha(J/(k+'.json')),
                original_budgets_matched=True,warning=r['totals']['warn_any'])
        proof=PUB/'complete'/(k+'.json')
        if proof.exists():
            x=read(proof)
            check(x['ticket_sha256']==receipt[k]['ticket'] and x['source']==REV and
                x['assets'] and all(a['state']=='uploaded' and a==read(PUB/'proofs'/(a['name']+'.json'))
                                     for a in x['assets']),'release mismatch')
            receipt[k]['assets']=[a['id']for a in x['assets']]
    first=min(ts(leases[k]['started']) for k in PROBES)
    last=max(ts(leases[k]['ended']) for k in PROBES)
    left=max(ts(log[k][0]['at'])for k in PROBES)
    right=min(ts(log[k][-1]['at'])for k in PROBES)
    check(right>left+60,'short overlap')
    # Integer timestamps are rounded down. Equality with the boundary is safe
    # only for the worker supplying the actual first/last endpoint.
    def during(k):
        return [(a,b)for a,b in zip(log[k],log[k][1:])
            if (ts(a['at'])>left or (k in PROBES and a['update']==1 and ts(a['at'])==left))
            and (ts(b['at'])<right or (k in PROBES and b['update']==8 and ts(b['at'])==right))]
    def before(k,n):
        return [(a,b)for a,b in zip(log[k],log[k][1:])if ts(b['at'])<first][-n:]
    def after(k,n):
        return [(a,b)for a,b in zip(log[k],log[k][1:])if ts(a['at'])>last][:n]
    pre=summary({k:measure(before(k,32))for k in OLD})
    pre6=summary({k:measure(before(k,6))for k in OLD})
    mid=summary({k:measure(during(k))for k in ALL})
    check(min(v['n']for v in mid['worker'].values())>=3,'insufficient complete cycles')
    post=summary({k:measure(after(k,6))for k in OLD})
    check(all(v['n']==6 for v in post['worker'].values()),'recovery incomplete')
    base=(pre6['decisions_s']+post['decisions_s'])/2
    gain=mid['decisions_s']/base
    obs=lines(D/'observations.jsonl')
    inside=[v for v in obs if left+1<v['unix']<right]
    check(len(inside)>=5 and all(set(x['pids'])=={t['pid']for t in leases.values()}for x in inside),'GPU overlap')
    used,free,util,power=zip(*[tuple(map(float,z['gpu'].split(','))) for z in inside])
    cores=(inside[-1]['cpu_us']-inside[0]['cpu_us'])/1e6/(inside[-1]['unix']-inside[0]['unix'])
    resources=dict(gpu_samples=len(inside),gpu_mib_median=st.median(used),gpu_mib_max=max(used),
        gpu_free_min=min(free),gpu_util_mean=st.mean(util),gpu_power_w_mean=st.mean(power),cpu_cores=cores)
    # Independent sensitivity check. Linearly prorate only the two edge cycles
    # of each trajectory. Count no steps before update 1 or after update 8.
    def frac(k,t):
        h=log[k]
        for a,b in zip(h,h[1:]):
            lo,hi=ts(a['at']),ts(b['at'])
            if lo<=t<=hi:return a['update']+(t-lo)/(hi-lo)
        raise ValueError('outside recorded interval')
    def interval(keys,lo,hi):
        u=sum(frac(k,hi)-frac(k,lo) for k in keys)
        return dict(begin=stamp(lo),end=stamp(hi),seconds=hi-lo,
                    updates_interpolated=u,decisions_s=N*u/(hi-lo))
    exact=interval(ALL,left+1,right-1)
    inc=interval(OLD,first,last)
    net=interval(OLD,first,last)
    net['decisions_s']+=N*64/(last-first)
    net['updates_interpolated']+=64
    lost=(last-first)*(1-inc['decisions_s']/base)
    return dict(at=now(),source=REV,registry=REG,scientific_jobs_added=0,incumbents=old_pid,
        controls=receipt,pre32=pre,pre6=pre6,full14=mid,post6=post,resources=resources,
        common_begin=stamp(left),common_end=stamp(right),reference_six_decisions_s=base,
        relative_to_flanks=gain,relative_to_long_control=mid['decisions_s']/pre['decisions_s'],
        incumbent_rate_ratio=mid['original_six_decisions_s']/base,
        interpolated_common=exact,trial_including_startup=net,incumbents_including_startup=inc,
        estimated_incumbent_delay_s=lost,probe_units=64,decisions_per_update=N,
        scope='One shared GPU. Six live full fits plus eight 8-update native probes. Exact original update budgets. Rates sum worker-level completed cycles per elapsed second. Reference is the mean of the two six-cycle controls. Boundary interpolation is a sensitivity check, not a count of complete cycles. Delay is an estimate against the six-worker reference.')
if __name__=='__main__':print(json.dumps(analyze(),allow_nan=False,indent=2))
