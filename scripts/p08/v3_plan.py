"""Frozen definitions for standalone post-P08 D57 qualification and throughput."""
from p07.common import ROOT,W,BASE,check,read,sha
CONFIG=ROOT/'experiments/terrain_memory/p08/v3_campaign.json'
PLAN=read(CONFIG)
REG=read(CONFIG.with_name('runtime.json'))
LINES=dict(REG,dynamics=PLAN['dynamics'])
PUB=BASE/'P04-release-20261212-d57'
FINAL_ROOT=BASE/('MCP-RL-p04-'+PLAN['final'][:12])/'work/p04'
FINAL_JOB='P04-dev-P8-closed-report'
D=W/'P08-v3-study'
GATE='P04-dev-P8-speed-check-03'
PREFIX='P04-dev-P8-v3-'
LAYOUTS=PLAN['layouts']
SHORT=PLAN['short']
LONG=PLAN['long']
ORDER=PLAN['order']
ARMS=LONG['arms']
PANELS=LONG['panels']
CANDIDATES=tuple('ABCDEF')
PRIOR=tuple('P04-dev-P8-speed-check-0'+str(i)for i in (1,2))+tuple(f'P04-dev-P8-w14-{i:02d}'for i in range(8))
PRELUDE=['gate','eight']+['rate-'+k for k in ORDER]
EVALUATIONS=['panel-'+a+'-'+p for a in ARMS for p in PANELS]
ALL=PRELUDE+['reference']+['long-'+k for k in CANDIDATES]+EVALUATIONS+['summary']
def job(stage):
    check(stage in ALL,'unknown stage '+stage)
    return GATE if stage=='gate' else PREFIX+stage

def case(stage):
    if stage=='reference':return 'reference',4,1,'fixed'
    check(stage.startswith(('rate-','long-')) and stage in ALL,'not a rate/long case')
    k=stage.split('-')[-1]
    return k,*LAYOUTS[k]

def specs(stage):
    label,procs,lanes,_=case(stage)
    n=procs*lanes
    if stage.startswith('rate-'):
        # Same 48 paths in each layout. The second pass rotates the process
        # and lane assignment. No same-seed duplicate inside a wave.
        keys=list(range(SHORT['seed_first'],SHORT['seed_first']+SHORT['seeds']))
        sequence=keys+keys[7:]+keys[:7]
        pairs=[(SHORT['objective'],seed) for seed in sequence]
    else:
        pairs=[(a,s)for s in LONG['seeds']for a in ARMS][:n]
    check(len(pairs)%n==0,'incomplete wave')
    groups=[]
    for i in range(0,len(pairs),n):
        batch=pairs[i:i+n]
        check(len(set(batch))==n,'duplicate simultaneous learner')
        groups.append([batch[x:x+lanes]for x in range(0,n,lanes)])
    return groups

def task(stage):
    ident=job(stage)
    if stage=='gate':
        return ident,[6,28,32768,4],['p08.v3_target']
    if stage=='eight':cost=[3,24,32768,3]
    elif stage.startswith('panel-'):cost=[3,14,8192,4]
    elif stage=='summary':cost=[1,3,0,1]
    else:
        _,p,n,_=case(stage)
        cost=[max(3,p),8+4*p+p*n, p*{1:4400,4:11264,8:19456}[n],5]
    return ident,cost,['p08.v3_stage',stage]

def validate():
    check(len(LINES)==10 and sum(x['jobs']for x in LINES.values())==665,'previous count')
    check(len(ALL)==len(set(ALL)) and sorted(ORDER)==sorted(LAYOUTS)
          and set(ORDER)==set(CANDIDATES)|{'native','fixed'},'layout identities')
    check(SHORT['updates']==8 and SHORT['warmup_updates']==1 and SHORT['seeds']==24
          and SHORT['repeats']==2 and SHORT['decision_clock']==16384 and LONG['updates']==512
          and LONG['seeds'][0]==LONG['anchor']==8013,'budgets')
    for k in ORDER:
        seq=specs('rate-'+k)
        seeds=[s for batch in seq for proc in batch for a,s in proc]
        check(sorted(seeds)==sorted(list(range(8111,8135))*2),'unmatched seed set')
    check(all(len(specs('long-'+k))==1 for k in CANDIDATES),'long scope')
    for s in ALL:
        _,cost,_=task(s)
        check(1<=cost[0]<=6 and cost[2]+PLAN['safety']['gpu_free_reserve_mib']<96000,'pool limits')
    return sha(CONFIG)
