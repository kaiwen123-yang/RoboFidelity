"""Separate point alarms from launch invariants, physical exposure and trajectory outcomes.
Absolute limits are applied to the repeat controls too. Each block = independent input seed.
"""
import numpy as np
from math import isfinite
from p07.common import check
BW=149.17486248
# Reuse the original joint and velocity hard limits. Keep the original 1% BW
# force threshold on whole-episode peak and the equivalent 4 ms peak impulse.
MAX=dict(max_q=.001, max_v=.05, max_xy=.002, q_rms=.00005, v_rms=.002,
         peak_max_delta_N=.01*BW,peak4_max_delta_Ns=.01*BW*.004,
         max_fz=.30*BW,worlds_gt_limit=5,impulse_mae_Ns=.001,peak_mae_N=.01,
         impulse_max_Ns=.01*BW*.24,mean_bonus_delta=.0005,
         sustained_flips=4,held_flips=6,quiet_flips=4,contact_flips=24,off_flips=24)
# Candidate minus same-width reference repeat. Raw spikes remain reportable.
MARGIN=dict(worlds_gt_limit=1.,contact_flips=3.,off_flips=3.,sustained_flips=1.,
            held_flips=1.,peak_mae_N=.002,peak4_mae_Ns=.00001,impulse_mae_Ns=.00025)
def judge(rows):
    check(len(rows)>=4 and len({r['seed'] for r in rows})==len(rows),'distinct blocks')
    hard=[];tails=[];per={};pairs=('aa','ab','ab2','bb')
    for r in rows:
        check(r['mode']=='stock' and r['steps']==12 and r['worlds']==512,'unchanged solver')
        for k in pairs:
            check(len(r[k])==2,'complete lane')
            for idx,z in enumerate(r[k]):
                tag=f"{r['seed']}/{k}/{idx}"
                check(z['n_fz']==245760 and len(z['hard'])==8,'full observations')
                hard.extend([tag+'/'+field for field,v in z['hard'].items() if v])
                tails.extend([tag+'/'+field for field,cap in MAX.items() if not isfinite(z[field]) or abs(z[field])>cap])
                check(all(isfinite(z[field]) for field in MARGIN),'finite comparisons')
    for key,limit in MARGIN.items():
        x={k:np.array([np.mean([z[key] for z in r[k]]) for r in rows])for k in pairs}
        delta=.5*(x['ab']+x['ab2'])-x['aa']
        # All held-out input seeds are kept together. Leave-one-block-out
        # sensitivity is a robustness check, not a statistical confidence bound.
        full=float(np.mean(delta))
        upper=max(float(np.delete(delta,i).mean())for i in range(len(rows)))
        per[key]=dict(means={k:float(v.mean()) for k,v in x.items()},delta=full,
            worst_leave_one_out=upper,limit=limit,passed=bool(max(upper,full)<=limit))
    return dict(invariant_failures=hard,absolute_failures=tails,increments=per,
                passed=not hard and not tails and all(v['passed'] for v in per.values()),
                original_point_alarm={k:sum(z['max_fz']>.01*BW for r in rows for z in r[k])for k in pairs},
                absolute_limits=MAX,scope='Open loop. Repeats and candidates subject to absolute limits. Require independent 12 s frozen-policy tests and training controls as well.')
