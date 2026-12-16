"""P04 E12 CPU scoring of the complete 500 Hz recordings and first-failure histories."""
import os
import sys
import traceback
from pathlib import Path

import numpy as np

from p02x.resident import FLAGS, head, read
from p02x.storage import check, now
from p02x.ladder import sha
from p03 import e11_signal as signal, e11_work as work
from p03.cmd_common import save
from p04 import e12_eval as ev

# Rows correspond to FL,FR,RL,RR projections in the independent P04 review.
BASIS = .5*np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1.]])
MODES = ('common','front_rear','left_right','diagonal')
RULE = dict(
    population='384 commands cases, 320 with scheduled stops. All failures stay in the denominators.',
    failures='First terminating decision only, bitwise reasons may overlap. Before, waiting, '
             'first 1.5 s from release, then remaining tail. Times at the decision endpoint.',
    main='Completed 12 s, E11 entry/settle/recovery plus actual projected position increments '
         'at least half requested in the 1 s before stop and after release. Report 50 Hz and dense separately.',
    support='Original E11 two_after requires each diagonal after individual unloading, no ordering. '
            'Exchange here requires an ordered A to B (or B to A) visit within a window. In each visit, '
            'both feet carry >=10% XML body weight for 21 successive points (40 ms span) and both '
            'opposite feet are simultaneously below 1 N for three consecutive points inside that run. '
            'Visits are ordered by such low-force evidence. A load confirmation must be complete '
            'before the opposite visit starts. This conservative contact proxy is not a command.',
    conditional='Pre, post, late and 500 Hz work follow E11 on complete trials. In addition, '
                'per-window support and spectra use all trials reaching that window without failure. '
                'Absolute joint work is sampled endpoint quadrature, not exact native work.',
    directions='Position increments projected onto integrated commanded yaw at each decision. '
               'No credit for displacement orthogonal to the command.',
    force_modes='Orthonormal projections of FL,FR,RL,RR vertical forces, not actual moments. '
                'Power shares at 25 Hz use the 500 Hz trace with the mean removed, including zero AC counts.')


def key(arm,seed,panel):
    return f'P04-dev-E12score-{arm}-{seed}-{panel}'


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(np.int8))).reshape(-1,2)


def exchanges(fz,n=21):
    """Return counts, first ordered confirmation time and direction at 2 ms resolution."""
    loaded = fz>=signal.TH
    low = fz<1.
    high_pair = np.stack([loaded[:,a]&loaded[:,b] for a,b in signal.DIAG])
    low_pair = np.stack([low[:,a]&low[:,b] for a,b in signal.DIAG])
    visits = []
    for diag in (0,1):
        unloaded = low_pair[1-diag]
        evidence = unloaded[2:] & unloaded[1:-1] & unloaded[:-2]
        for left,right in runs(high_pair[diag]):
            if right-left<n:
                continue
            found = np.flatnonzero(evidence[left:right-2])
            if len(found):
                first_low = left+int(found[0])
                visits.append((max(left+n-1,first_low+2),first_low,diag))
    previous = None
    count,first,direction = 0,-1,-1
    for end,start,diag in sorted(visits):
        if previous is not None:
            if diag==previous[1] or start<=previous[0]:
                continue
            count += 1
            if first<0:
                first,direction = end,diag
        previous = end,diag
    return count,first,direction


def temporal(fz,x,ids,case):
    stop,restart,first = x['stop'][ids],x['restart'][ids],x['first'][ids]
    windows = {}
    for label,start in (('pre',stop-50),('post',restart),('late',restart+10),('tail',restart+100)):
        valid = first>=start+50
        sample = fz[start[valid,None]*10+np.arange(500),ids[valid,None]].astype(float)
        prefix = label+'_'
        counts = np.full((len(ids),3),-1,dtype=int)
        if valid.any():
            counts[valid] = [exchanges(z) for z in sample]
        case[prefix+'window_valid'] = valid
        case[prefix+'switch_count'] = counts[:,0]
        case[prefix+'switch_at'] = counts[:,1]
        case[prefix+'switch_to'] = counts[:,2]
        diag = counts[:,0]>0
        summary = dict(scheduled=len(ids),available=int(valid.sum()),
                       exchange=int(diag.sum()),two_changes=int((counts[:,0]>=2).sum()),
                       exchange_on_complete=int((diag&case['full']).sum()),
                       first_exchange_ms=signal.q(2*(counts[diag,1]+1)),
                       direction_counts=[int((counts[:,2]==d).sum()) for d in (0,1)])
        windows[label] = summary
        frac = np.full(len(ids),np.nan)
        amp = np.full((len(ids),4),np.nan)
        if valid.any():
            modes = sample@BASIS.T
            power = np.abs(np.fft.rfft(modes,axis=1)/500.)**2
            power[:,0] = 0
            power[:,1:-1] *= 2
            total = power.sum((1,2))
            check(np.allclose(total,sample.var(axis=1).sum(1)),'Parseval or leg order')
            at25 = power[:,25]
            amp[valid] = np.sqrt(at25)
            frac[valid] = at25.sum(1)/np.maximum(total,1.e-16)
            summary.update(zero_ac=int((total<=1.e-16).sum()),force_25_share=signal.q(frac),
                           mode_25_rms_N={k:signal.q(amp[:,j]) for j,k in enumerate(MODES)},
                           pooled_25_share_by_mode=(at25.sum(0)/max(1.e-16,at25.sum())).tolist())
        case[prefix+'force_share_25'] = frac
        case[prefix+'mode_25_rms'] = amp
    return windows


def summarize_cases(c,mask):
    counts = {k:int(c[k][mask].sum()) for k in (
        'full','fall','joint_limit','nonfinite','before','settled','dense_settled','speed','progress',
        'joint','dense_joint','position_ok','directed_joint','directed_dense_joint','exchange_joint',
        'fall_pre','fall_wait','fall_early','fall_late')}
    counts.update(n=int(mask.sum()),valid_post=int(c['post_window_valid'][mask].sum()),
                  post_switch=int((c['post_switch_count'][mask]>0).sum()),
                  post_switch_full=int(((c['post_switch_count']>0)&mask&c['full']).sum()),
                  post_m=signal.q(c['post_position_m'][mask]),post_J=signal.q(c['post_work_J'][mask]),
                  post_J_per_m=signal.q(c['post_J_m'][mask]),
                  fall_from_release_s=signal.q(c['failure_from_release_s'][mask&c['fall']]))
    return counts


def outcome(src,out):
    s = signal.analyze(src,save_cases=True,output=out)
    save(out/'signal.json',s)
    w = work.analyze(src,output=out)
    save(out/'work.json',w)
    check(w['torque_source']=='native actuator_force','missing motor force')
    with np.load(src/'commands.npz') as z:
        x = dict(z)
    with np.load(src/'native500.npz') as z:
        fz = z['fz']
    with np.load(out/'e11_signal_cases.npz') as z:
        c = {k:z[k] for k in ('world','stop','restart','first','full','reason','before','settled',
                              'dense_settled','speed','progress','joint','dense_joint',
                              'late__ctrl_frac25','late__ctrl_step','late__q_frac25')}
    ids = c['world']
    check(len(ids)==320 and np.array_equal(ids,np.flatnonzero(x['stop']>=0)),'scheduled cohort')
    with np.load(out/'work500.npz') as z:
        check(np.array_equal(z['ids'],ids) and np.array_equal(z['full'],c['full']),'work denominator')
        distances = z['progress_m']
        c.update(pre_position_m=distances[:,0],post_position_m=distances[:,1],
                 late_position_m=distances[:,2],full_position_m=distances[:,3],
                 post_work_J=z['work_J'][:,1],post_J_m=z['work_J_per_m'][:,1],
                 full_work_J=z['work_J'][:,3],full_J_m=z['work_J_per_m'][:,3],
                 position_ok=z['valid']&(distances[:,:2]>=.5*z['expected_m'][:,:2]).all(1))
    c['directed_joint'] = c['joint']&c['position_ok']
    c['directed_dense_joint'] = c['dense_joint']&c['position_ok']
    for name,bit in [('fall',1),('joint_limit',2),('nonfinite',4)]:
        c[name] = (c['reason']&bit)!=0
    first,stop,b = c['first'],c['stop'],c['restart']
    c.update(fall_pre=c['fall']&(first<stop),
             fall_wait=c['fall']&(first>=stop)&(first<b),
             fall_early=c['fall']&(first>=b)&(first<b+75),
             fall_late=c['fall']&(first>=b+75),
             failure_from_release_s=np.where(first<600,.02*(first+1-b),np.nan),
             failure_from_stop_s=np.where(first<600,.02*(first+1-stop),np.nan))
    check(np.array_equal(c['fall'],c['fall_pre']|c['fall_wait']|c['fall_early']|c['fall_late']),
          'failure accounting')
    windows = temporal(fz,x,ids,c)
    c['exchange_joint'] = c['directed_dense_joint']&(c['post_switch_count']>0)
    c['group'] = x['groups'][ids//32]
    c['draw'] = ids%32
    np.savez_compressed(out/'cases.npz',**c)
    return dict(all384=s['performance']['all'],stops=summarize_cases(c,np.ones(len(ids),bool)),
                by_group={str(g):summarize_cases(c,c['group']==g) for g in np.unique(c['group'])},
                windows=windows,legacy={label:{k:s[label][k] for k in (
                    'worlds','peaks_at25','foottraces','two_raw','two_after','ctrl','force_frac25')}
                    for label in ('pre','post','late')},torque=w['torque_source'],
                full_work=w['all']['windows']['full']['work_J'],
                full_J_m=w['all']['windows']['full']['work_J_per_m'])


def score(arm,seed,panel):
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS') and arm in ev.train.ARMS
          and seed in ev.train.SEEDS and panel in ev.PANELS,'unregistered score')
    source = ev.closed(ev.key(arm,seed,panel))
    r = read(source/'summary.json')
    src = Path(r['recordings'])
    check(r['ok'] and (r['arm'],r['seed'],r['panel'])==(arm,seed,panel) and
          src==(ev.closed(ev.PRIOR) if r['reused'] else source) and
          sha(src/'commands.npz')==r['metrics']['artifact_sha256'] and
          sha(src/'native500.npz')==r['native_sha'],'raw data integrity')
    out = ev.OUT/key(arm,seed,panel)
    out.mkdir(parents=True,exist_ok=False)
    try:
        row = outcome(src,out)
        files = ['signal.json','work.json','cases.npz','e11_signal_cases.npz','work500.npz']
        row.update(id=out.name,ok=True,passed=False,updates=0,physics_steps=0,source=head(),
                   at=now(),driver=sha(Path(__file__)),arm=arm,seed=seed,panel=panel,rule=RULE,
                   recorded_by=src.name,parent=source.name,parent_sha=sha(source/'summary.json'),
                   checkpoint=r['checkpoint'],matrix_sha=r['metrics']['matrix_sha256'],
                   initial_sha256=r['initial_sha256'],schedule_sha256=r['schedule_sha256'],
                   files={k:sha(out/k) for k in files},**FLAGS)
        save(out/'summary.json',row)
        print(out.name,row['stops'],flush=True)
    except BaseException:
        save(out/'interruption.json',dict(at=now(),error=traceback.format_exc(),passed=False,**FLAGS))
        raise


if __name__=='__main__':
    score(sys.argv[1],int(sys.argv[2]),sys.argv[3])
