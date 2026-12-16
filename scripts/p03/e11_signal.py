"""P03 E11 frequency, support and command diagnostics on one closed commands panel.

analyze(folder) only reads two archives. Optional save_cases=True creates one
new e11_signal_cases.npz, never replacing a previous case record.
"""
from pathlib import Path
import json
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

BW = 149.17486248  # original XML sum(body_mass)*9.81 N, unchanged by external force
TH = BW*.10
LEGS = ('FL','FR','RL','RR')
DIAG = ((0,3),(1,2))
WINDOWS = ('pre','post','late')


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def q(x):
    vals = np.asarray(x,dtype=float).ravel()
    vals = vals[np.isfinite(vals)]
    return np.percentile(vals,[5,50,95]).tolist() if len(vals) else None


def norm_mean(x):
    return np.sqrt(np.mean(np.square(x),axis=(1,2)))


def window_all(x,n):
    return sliding_window_view(x,n,axis=1).all(-1)


def both(x):
    return np.stack([x[:,:,a]&x[:,:,b] for a,b in DIAG],axis=2)


def paired_reference(fz):
    high = fz>=TH
    together = both(high)
    low = window_all(fz<1.,3)
    previous = np.zeros_like(high)
    # Before a candidate start t each foot must have completed a run
    # [s,s+2] with s+2<t. No cross-window carry and no simultaneity required.
    previous[:,3:] = np.maximum.accumulate(low[:,:-1],axis=1)
    prepared = both(previous)
    details = {}
    result = {}
    after = {}
    for n in (6,11,21,31):
        ok = window_all(together,n)
        fresh = ok & prepared[:,:ok.shape[1]]
        details[f'raw_{n}'] = ok.any(1)
        details[f'prior_low_{n}'] = fresh.any(1)
        result[str(n)] = int(ok.any(1).all(1).sum())
        after[str(n)] = int(fresh.any(1).all(1).sum())
        if n==21:
            for label,mask in (('raw',ok),('prior_low',fresh)):
                details[label+'_40ms_confirm_index'] = np.where(mask.any(1),mask.argmax(1)+20,-1)
    rises = ((~high[:,:-1])&high[:,1:]).sum(1)
    details['load_crossings'] = rises
    details['prior_unloaded'] = low.any(1)
    details['load_fraction'] = high.mean(1)
    return dict(two_raw=result['21'],two_after=after['21'],
                any_raw=int(details['raw_21'].any(1).sum()),
                any_after=int(details['prior_low_21'].any(1).sum()),
                sensitivity=result,sensitivity_after=after,
                raw40_by_diagonal=details['raw_21'].sum(0).tolist(),
                after40_by_diagonal=details['prior_low_21'].sum(0).tolist(),
                all_feet_low_once=int(low.any(1).all(1).sum()),
                count_load_cross_per_foot=q(rises.mean(1))),details


def trace50(x,prefix,cases):
    """Per-world multi-channel Parseval power. The 25 Hz Nyquist bin is single-sided."""
    x = x.astype(float)
    s = x-x.mean(1,keepdims=True)
    coeff = (s*((-1.)**np.arange(50))[None,:,None]).mean(1)
    power = np.abs(np.fft.rfft(s,axis=1))**2
    power[:,1:-1] *= 2
    pooled = power.sum(2)
    peak = pooled[:,1:].argmax(1)+1
    total = np.square(s).sum(2).mean(1)
    peak = np.where(total>1e-20,peak,0)
    share = np.square(coeff).sum(1)/np.maximum(1e-20,total)
    amp = np.sqrt(np.square(coeff).mean(1))
    delta = np.diff(x,axis=1)
    step = norm_mean(delta)
    lag2 = norm_mean(x[:,2:]-x[:,:-2])
    a,b = delta[:,:-1],delta[:,1:]
    size = np.linalg.norm(a,axis=2)*np.linalg.norm(b,axis=2)
    cos = np.divide((a*b).sum(2),size,out=np.zeros_like(size),where=size>1e-16)
    denom = (size>1e-16).sum(1)
    def ratio(a):
        return np.divide(a,denom,out=np.full(len(x),np.nan),where=denom>0)
    inverse = ratio(((cos<0)&(size>1e-16)).sum(1))
    cos_mean = ratio(cos.sum(1))
    for k,v in dict(peak=peak,frac25=share,signed25=coeff,rms25=amp,step=step,two_step=lag2,
                    reversing_fraction=inverse,adjacent_cos=cos_mean).items():
        cases[prefix+'_'+k] = v
    return dict(n=len(x),peak25=int((peak==25).sum()),constant=int((peak==0).sum()),
                frac25=q(share),amplitude25_rms=q(amp),step_rms=q(step),two_step_rms=q(lag2),
                over50pct=int((share>.5).sum()),adjacent_reverse_fraction=q(inverse),
                adjacent_delta_cosine=q(cos_mean),
                joint_amp25_median=np.median(np.abs(coeff),axis=0).tolist() if len(x) else None)


def relative_angle(a,b):
    phase = np.angle(a*np.conj(b))
    return np.where((np.abs(a)>1.e-10)&(np.abs(b)>1.e-10),phase,np.nan)


def circular(x):
    x = x[np.isfinite(x)]
    if not len(x):
        return dict(n=0)
    v = np.exp(1j*x).mean()
    return dict(n=len(x),mean_deg=float(np.degrees(np.angle(v))) if abs(v)>1e-10 else None,
                concentration=float(abs(v)),opposed_within45=int((abs(x)>=.75*np.pi).sum()),
                same_within45=int((abs(x)<=.25*np.pi).sum()))


def spectrum(fz,ctrl,native_u,joint,rate):
    cases = {}
    support,load_cases = paired_reference(fz)
    cases.update(load_cases)
    # Match the historical force analysis, including its storage precision for centering.
    ft = np.fft.rfft(fz-fz.mean(1,keepdims=True),axis=1)
    mag = np.abs(ft)
    peak = mag[:,1:].argmax(1)+1
    peak = np.where(mag[:,1:].max(1)>0,peak,0)
    p = np.square(mag)
    p[:,1:-1] *= 2.
    frac = p[:,25]/np.maximum(1e-20,p[:,1:].sum(1))
    cases.update(force_peak=peak,force_frac25=frac,force_amp25=2*mag[:,25]/500,
                 mean_fz=fz.mean(1),force_phase25_rad=np.angle(ft[:,25]))
    ctrl_report = trace50(ctrl,'ctrl',cases)
    ctrl_report.update(amplitude25_rms_rad=ctrl_report['amplitude25_rms'],
                       step_rms_rad=ctrl_report['step_rms'],two_step_rms_rad=ctrl_report['two_step_rms'])
    joint_report = trace50(joint,'q',cases)
    rate_report = trace50(rate,'dq',cases)
    # Compare Fourier angles using the actual 500 Hz position-target stream.
    # Both arrays use the native storage index. A force is evaluated 0.2 ms
    # before the saved state. There is no sign-free phase at the 50 Hz Nyquist limit.
    u = native_u.astype(float)
    centered = u-u.mean(1,keepdims=True)
    uh = np.fft.rfft(centered,axis=1)[:,25].reshape(-1,4,3)
    held_phase = np.mean(u.reshape(len(fz),50,10,12),axis=2)
    hold_report = trace50(held_phase,'target_mean20',cases)
    cases['native_ctrl_frac25'] = (2*np.square(np.abs(uh/500)).sum((1,2))
                                 /np.maximum(1e-20,np.square(centered).sum(2).mean(1)))
    cases['actual_ctrl_phase25_rad'] = np.angle(uh)
    relative = relative_angle(ft[:,25,:,None],uh)
    cases['force_minus_ctrl_phase25_rad'] = relative
    coupling = {leg:{axis:circular(relative[:,j,k]) for k,axis in enumerate(('hip','thigh','calf'))}
                for j,leg in enumerate(LEGS)}
    pair_phase = {}
    for a,b in ((0,1),(2,3),(0,3),(1,2)):
        label = LEGS[a]+'_'+LEGS[b]
        phase = relative_angle(ft[:,25,a],ft[:,25,b])
        cases[label+'_fz_phase25_rad'] = phase
        angular = relative_angle(uh[:,a,:],uh[:,b,:])
        cases[label+'_ctrl_phase25_rad'] = angular
        pair_phase[label] = dict(fz=circular(phase),ctrl_by_joint=[circular(angular[:,i]) for i in range(3)])
    beat = fz.astype(float).sum(-1).reshape(len(fz),50,10)
    cases['mean_sum_fz_by_native_phase'] = beat.mean(1)
    cases['even_minus_odd_sum_fz_by_native_phase'] = beat[:,::2].mean(1)-beat[:,1::2].mean(1)
    report = dict(worlds=len(fz),foottraces=4*len(fz),median_spectral_peak=q(peak),
                  peaks_at25=int((peak==25).sum()),peaks_at50=int((peak==50).sum()),
                  peaks_at100=int((peak==100).sum()),over20=int((peak>20).sum()),
                  zero_ac_foottraces=int((peak==0).sum()),force_frac25=q(frac),
                  force_amp25_N=q(cases['force_amp25']),peak25_by_leg=(peak==25).sum(0).tolist(),
                  phase_mean_sum_fz=beat.mean((0,1)).tolist() if len(fz) else None,
                  ctrl=ctrl_report,mean_target_per_20ms=hold_report,
                  native_ctrl_frac25=q(cases['native_ctrl_frac25']),
                  joint_angle=joint_report,joint_rate=rate_report,
                  force_minus_ctrl25=coupling,pair_phase25=pair_phase,**support)
    return report,cases


def panel_metrics(x,ids,full,velocity):
    first,reason = x['first'],x['reason']
    active = np.arange(600)[:,None]<=first[None,:]
    stop,restart = x['stop'][ids],x['restart'][ids]
    req = x['request']
    yaw = np.cumsum(.02*x['omega'],axis=0)
    fwd = np.cos(yaw)*x['vel'][:,:,0]+np.sin(yaw)*x['vel'][:,:,1]
    speed = np.linalg.norm(x['vel'][:,:,:2],axis=2)
    flags = {k:np.zeros(len(ids),bool) for k in ('before','ever_stop','settled','dense_settled',
                                                 'speed','progress','joint','dense_joint')}
    cases = {k:np.full(len(ids),np.nan) for k in ('pre_m','post_m','late_m','pre_target_m','post_target_m',
                                                 'late_target_m','stop_net_m','track_mae_m_s')}
    for i in np.flatnonzero(full):
        j,a,b = int(ids[i]),int(stop[i]),int(restart[i])
        for key,t in [('pre',a-50),('post',b),('late',b+10)]:
            cases[key+'_m'][i] = .02*fwd[t:t+50,j].sum()
            cases[key+'_target_m'][i] = .02*req[t:t+50,j].sum()
        cases['stop_net_m'][i] = np.linalg.norm(x['pose'][b-1,j,:2]-x['pose'][a-1,j,:2])
        cases['track_mae_m_s'][i] = np.abs(fwd[:,j]-req[:,j]).mean()
        flags['before'][i] = fwd[a-50:a,j].sum()>=.5*req[a-50:a,j].sum()
        flags['ever_stop'][i] = sliding_window_view(speed[a:b,j]<=.05,11).all(-1).any()
        flags['settled'][i] = (speed[b-11:b,j]<=.05).all()
        flags['dense_settled'][i] = (np.linalg.norm(velocity[b*10-101:b*10,j,:2],axis=1)<=.05).all()
        flags['speed'][i] = sliding_window_view(fwd[b:b+75,j]>=.8*req[b:b+75,j],11).all(-1).any()
        flags['progress'][i] = fwd[b:b+50,j].sum()>=.5*req[b:b+50,j].sum()
    move = flags['before']&flags['speed']&flags['progress']
    flags['joint'] = move&flags['settled']
    flags['dense_joint'] = move&flags['dense_settled']
    def failures(selected):
        return dict(n=len(selected),completed=int((first[selected]==600).sum()),
                    failed=int((first[selected]<600).sum()),fall=int(((reason[selected]&1)!=0).sum()),
                    joint_limit=int(((reason[selected]&2)!=0).sum()),nonfinite=int(((reason[selected]&4)!=0).sum()),
                    warnings=int(((x['warning'][:,selected]!=0)&active[:,selected]).sum()))
    report = dict(all=failures(np.arange(len(first))),stops=failures(ids),
                  counts={k:int(v.sum()) for k,v in flags.items()},
                  quantiles={k:q(v) for k,v in cases.items()})
    cases.update(flags)
    return report,cases


def analyze(folder,save_cases=False,output=None):
    """Return a JSON-safe dict. No writing by default. The caller owns any output directory."""
    folder = Path(folder)
    with np.load(folder/'commands.npz',allow_pickle=False) as z:
        x = {k:z[k] for k in ('ctrl','pose','vel','warning','request','omega','first','reason','stop','restart','groups')}
    n = len(x['first'])
    check(x['ctrl'].shape==(600,n,12) and x['pose'].shape==(600,n,19) and x['vel'].shape==(600,n,18),
          'unexpected command grid')
    check(np.array_equal(x['reason']==0,x['first']==600) and np.all((x['first']>=0)&(x['first']<=600)),
          'invalid termination clock')
    ids = np.flatnonzero(x['stop']>=0)
    check(n==384 and len(ids)==320 and np.array_equal(ids,np.flatnonzero(x['restart']>=0)),'panel denominator')
    a,b = x['stop'][ids],x['restart'][ids]
    check(np.all((a>=50)&(b-a>=11)&(b<=525)),'truncated window')
    full = x['first'][ids]==600
    good = ids[full]
    valid = np.arange(600)[:,None]<=x['first'][None,:]
    alignment = {}
    with np.load(folder/'native500.npz',allow_pickle=False) as z:
        check(abs(float(z['dt'])-.002)<1e-9,'native clock')
        for k,field in [('qpos','pose'),('qvel','vel'),('ctrl','ctrl'),('warning','warning')]:
            values = z[k]
            ref = x[field]
            check(values.shape==(6000,*ref.shape[1:]),'native field shape '+k)
            saved = values[9::10]
            delta = (saved!=ref)&~(np.isnan(saved)&np.isnan(ref))
            mismatch = delta if delta.ndim==2 else delta.any(-1)
            alignment[k] = dict(unequal_rows=int(mismatch.sum()),unequal_valid_rows=int((mismatch&valid).sum()))
            if k=='ctrl':
                native_ctrl = values
            if k=='qvel':
                native_vel = values
            del values,saved,delta
        fz = z['fz']
        actor = z['normalized_actor'] if 'normalized_actor' in z else None
        check(actor is None or actor.shape==x['ctrl'].shape,'unexpected raw actor field')
    check(fz.shape==(6000,n,4),'force grid')
    check(not any(alignment[k]['unequal_valid_rows'] for k in ('qpos','qvel')), 'native state not aligned')
    performance,case = panel_metrics(x,ids,full,native_vel)
    case.update(world=ids,full=full,first=x['first'][ids],reason=x['reason'][ids],stop=a,restart=b)
    out = dict(scheduled=320,full=int(full.sum()),excluded_failed=int((~full).sum()),alignment=alignment,
               threshold_N=TH,performance=performance,percentiles=[5,50,95],
               normalized_actor_available=actor is not None,
               channels='normalized_actor is the pre-intervention normalized output if recorded. '
                        'ctrl is the applied end-of-hold target in radians. mean_target_per_20ms '
                        'averages all ten within-hold samples including split-delay commands. '
                        'native_ctrl_frac25 uses the complete 500 Hz target stream. '
                        'joint_angle is measured position in rad. joint_rate is measured rad/s.',
               definition='pre [-1,0) s before stop, post [0,1) s and late [0.2,1.2) s from restart. '
               'Each 500 Fz samples and 50 target or measured joint samples. Rectangular demeaned spectra. '
               'Control power pools 12 channels with doubled positive frequencies except Nyquist. '
               'Signed 25 Hz target coefficient has only two polarities at 50 Hz. Angular statistics use '
               'recorded 500 Hz held ctrl and Fz with matching storage indices. Fz is evaluated 0.2 ms before saved state. '
               'No causal attribution. Diagonals FL/RR and FR/RL each independently require >=10% XML body weight per leg '
               'for 6/11/21/31 samples. Prior unload requires three consecutive <1 N per leg before the qualifying run within this window. '
               'All 320 cases retained for task rates, spectra and physical comparisons only on complete histories.',
               legs=list(LEGS),new_physics=0,updates=0,passed=False)
    for name,start in [('pre',a-50),('post',b),('late',b+10)]:
        t = start[full,None]+np.arange(50)
        u = start[full,None]*10+np.arange(500)
        force = fz[u,good[:,None]]
        ctrl = x['ctrl'][t,good[:,None]]
        joints = x['pose'][t,good[:,None],7:19]
        rates = x['vel'][t,good[:,None],6:18]
        target = native_ctrl[u,good[:,None]]
        check(all(np.isfinite(v).all() for v in (force,ctrl,joints,rates,target)),'nonfinite complete trajectory')
        result,details = spectrum(force,ctrl,target,joints,rates)
        if actor is not None:
            raw = actor[t,good[:,None]]
            check(np.isfinite(raw).all(),'nonfinite actor output')
            result['normalized_actor'] = trace50(raw,'normalized_actor',details)
        result.update(scheduled=320,scheduled_feet=1280,excluded_failed=int((~full).sum()))
        if len(good):
            group = x['groups'][good//(n//len(x['groups']))]
            breaks = {}
            for label in np.unique(group):
                mask = group==label
                breaks[str(label)] = dict(n=int(mask.sum()),peaks_at25=int((details['force_peak'][mask]==25).sum()),
                    ctrl_peak25=int((details['ctrl_peak'][mask]==25).sum()),
                    two_raw=int(details['raw_21'][mask].all(1).sum()),
                    two_after=int(details['prior_low_21'][mask].all(1).sum()))
            result['by_group'] = breaks
        out[name] = result
        for k,v in details.items():
            dest = np.full((len(ids),*v.shape[1:]),np.nan,dtype=float)
            dest[full] = v
            case[name+'__'+k] = dest
    json.dumps(out,allow_nan=False)
    if save_cases:
        target=Path(output) if output is not None else folder
        with (target/'e11_signal_cases.npz').open('xb') as f:
            np.savez_compressed(f,**case)
    return out
