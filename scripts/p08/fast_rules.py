"""Fixed, fail-closed development checks, independent of production scores."""
from collections import defaultdict
from statistics import mean
from math import isfinite
MODES=('vector','graph','both')
def require(ok,msg):
    if not ok:raise ValueError(msg)

def compare(runs,mode):
    require(mode in MODES,'mode')
    baseline=[r for r in runs if r['mode']=='base']
    new=[r for r in runs if r['mode']==mode]
    require(len(baseline)==4 and len(new)==(2 if mode=='graph' else 1),'incomplete pair')
    refs=defaultdict(list)
    for r in baseline:
        require(len(r['rows'])==1,'baseline width')
        for row in r['rows']:refs[row['seed']].append(row)
    tests=[x for r in new for x in r['rows']]
    require(len(refs)==2 and all(len(v)==2 for v in refs.values()) and
            sorted(r['seed'] for r in tests)==sorted(refs),'unmatched seeds')
    results={};problems=[]
    for row in tests:
        a,b=refs[row['seed']];name=str(row['seed'])
        diffs={}
        for x in (a,b,row):
            require(x['actions']==131072 and x['state']['update']==8 and x['state']['optimizer']==17,
                    'budget or optimizer shape')
            for fld in ('mae','rewards','norms'):
                require(len(x[fld])==8 and all(isfinite(v)for v in x[fld]),'nonfinite or missing '+fld)
            if x['state']!=a['state']:problems.append(name+' initialization/RNG/episode counters')
            if x['actor']=='' or len(x['checkpoint'])!=64:problems.append(name+' checkpoint')
        for key in ('falls','joint_limit_events','warn_solver','warn_other','stop','cue','complete','partial','left','right','recovery'):
            if len({x['totals'][key]for x in (a,b,row)})!=1:problems.append(name+' '+key)
        # Counts in closed-loop trials can differ even when identical controls
        # are replayed elsewhere. Do not allow large changes or extra solver faults.
        for key,cap in [('exchange_events',32),('supported',96),('locked_windows',8),('warn_linesearch',4)]:
            vals=[x['totals'][key]for x in (a,b,row)]
            diffs[key]=vals
            if max(vals)-min(vals)>cap:problems.append(name+' '+key)
        for key,cap in [('mae',.002),('rewards',.01),('norms',.02)]:
            vals=[mean(x[key])for x in (a,b,row)]
            diffs[key]=vals
            scale=max(abs(vals[0]),1.) if key=='norms' else 1.
            if max(vals)-min(vals)>cap*scale:problems.append(name+' '+key)
        results[name]=diffs
    speed={}
    for metric in ('steady_s','wall_s'):
        old=[sum(x[metric]for x in batch) for batch in (baseline[:2],baseline[2:])]
        target=sum(x[metric]for x in new)
        require(all(isfinite(t) and t>0 for t in [*old,target]),'invalid time')
        speed[metric]=dict(native=old,candidate=target,mean_ratio=mean(old)/target,min_ratio=min(old)/target)
    perf=(speed['steady_s']['mean_ratio']>=1.10 and speed['steady_s']['min_ratio']>=1.05
          and speed['wall_s']['mean_ratio']>=1.05)
    return dict(training_ok=not problems,problems=problems,summary=results,speed=speed,speed_ok=perf)

def evaluate(batches,physical,modes):
    checks={}
    require(len(physical)==2 and len({v['seed']for v in physical})==2,'two different physics fixtures')
    for mode in modes:
        reports=[compare(run,mode) for run in batches]
        mechanics=all(v[mode]['passed'] for v in physical)
        numeric=all(r['training_ok'] for r in reports)
        faster=all(r['speed_ok']for r in reports)
        checks[mode]=dict(physics_ok=mechanics,training_ok=numeric,speed_ok=faster,
                      passed=bool(reports) and mechanics and numeric and faster,comparisons=reports)
    return checks
