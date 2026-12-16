"""Fixed sample sets and ranking for throughput, independent of training rewards."""
from collections import defaultdict
from p07.common import check
from p08.v3_plan import ARMS,CANDIDATES,LAYOUTS,LONG,ORDER,SHORT

def short_check(label,metrics,records,fixed=None):
    groups=defaultdict(list)
    for r in records:groups[r['seed']].append(r)
    expected=set(range(SHORT['seed_first'],SHORT['seed_first']+SHORT['seeds']))
    check(set(groups)==expected and all(len(g)==2 for g in groups.values())
          and metrics['actions']==48*8*16384 and metrics['policies']==48
          and metrics['workers']*metrics['lanes']*metrics['waves']==48,'short budget')
    check(all(r['updates']==8 and r['steps']==256 and r['actions']==131072
              and r['arm']=='coupled'for r in records),'short identity')
    mismatched=[];repeat_diff=[];initial_diff=[];seals={}
    for seed,g in groups.items():
        a,b=g
        if a['hash']!=b['hash']:repeat_diff.append(seed)
        initial=[a['state']['initial'],a['state']['schedule']]
        if initial!=[b['state']['initial'],b['state']['schedule']]:initial_diff.append(seed)
        seals[str(seed)]=dict(hash=a['hash'],initial=initial)
        if fixed is not None:
            ref=fixed[str(seed)]
            if ref['initial']!=initial:initial_diff.append(seed)
            if any(r['hash']!=ref['hash'] for r in g):mismatched.append(seed)
    warnings=metrics['events']
    trusted=(not initial_diff and not warnings['warn_solver'] and not warnings['warn_other']
             and metrics['clean'] and (label=='native' or not repeat_diff)
             and (label in ('fixed','native') or (fixed is not None and not mismatched)))
    return dict(eligible=trusted,initial_drift=sorted(set(initial_diff)),repeat_diff=sorted(repeat_diff),
                mismatched=sorted(mismatched),seals=seals,has_fixed_reference=fixed is not None)

def select(results):
    g=results.get('gate',{});h=results.get('eight',{})
    g4=['fixture','isolation','exact_updates','8011','8012',*map(str,range(8351,8357))]
    g8=['fixture','isolation',*map(str,range(8371,8375))]
    def passed(row,keys):
        return row.get('status') in ('engineering_pass','inspect') and all(row.get('checks',{}).get(k)is True for k in keys)
    four=passed(g,g4)
    eight=passed(h,g8)
    valid={};excluded={};rates={}
    for k in ORDER:
        r=results.get('rate-'+k,{})
        if 'metrics' in r:rates[k]=r['metrics']
        valid[k]=(r.get('status')=='measured' and r.get('validation',{}).get('eligible') is True)
    candidates=[]
    for k in CANDIDATES:
        reasons=[]
        if not four:reasons.append('V3 four-lane numerical checks')
        if LAYOUTS[k][1]==8 and not eight:reasons.append('eight-lane numerical checks')
        if not valid['fixed']:reasons.append('six independent fixed controls')
        if not valid[k]:reasons.append('occupancy, exact state, workload, warning or execution')
        if reasons:excluded[k]=reasons
        else:candidates.append(k)
    ranking=sorted(candidates,key=lambda k:(-rates[k]['steady_rate'],-rates[k]['inclusive_rate'],rates[k]['workers'],k))
    best=ranking[0] if ranking else None
    finalists=[]
    for k in ranking:
        if not any(LAYOUTS[v][1]==LAYOUTS[k][1] for v in finalists):
            finalists.append(k)
    native=rates.get('native') if valid['native'] else None
    gain={k:rates[best][k]/native[k] for k in ('steady_rate','inclusive_rate')}if best and native else {}
    return dict(selected=best,finalists=finalists,eligible_order=ranking,excluded=excluded,measurements=rates,
                four_exact=four,eight_exact=eight,gate_verdict=g.get('status'),
                four_process_speed_threshold=g.get('checks',{}).get('faster'),
                relative_to_six_native=gain,baseline_valid=valid['native'],
                purpose='Long engineering test only. No routing or scientific acceptance.')

def long_compare(records,ref):
    anchor=LONG['anchor']
    a={r['arm']:r for r in records if r['seed']==anchor}
    b={r['arm']:r for r in ref if r['seed']==anchor}
    check(set(a)==set(b)==set(ARMS) and len(b)==len(ref)==4,'anchor mismatch')
    result={}
    for arm,x in a.items():
        y=b[arm]
        sa,sb=x['state'],y['state']
        check(len(sa['states'])==len(sb['states'])==9,'full snapshots')
        diff={step:[k for k,v in state.items() if v!=sb['states'][step][k]] for step,state in sa['states'].items()}
        result[arm]=dict(exact=x['hash']==y['hash'],actor_equal=x['actor_hash']==y['actor_hash'],
            same_initial=sa['initial']==sb['initial'] and sa['schedule']==sb['schedule'],
            same_logs=sa['log']==sb['log'],state_deltas={k:v for k,v in diff.items()if v},
            candidate=x['hash'],reference=y['hash'])
    return dict(exact=all(z['exact'] for z in result.values()),anchor=anchor,comparisons=result)


def terminal_stages(decision,results):
    from p08.v3_plan import PRELUDE,EVALUATIONS
    stages=list(PRELUDE)
    if decision['finalists']:
        stages.append('reference')
        if results.get('reference',{}).get('status')=='trained':
            names=['long-'+k for k in decision['finalists']]
            stages.extend(names)
            if any(results.get(s,{}).get('status')=='trained' for s in names):stages.extend(EVALUATIONS)
    return stages
