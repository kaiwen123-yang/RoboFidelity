"""E09 independent stop dynamics. analyze(x) also accepts compatible 50 Hz panels."""
from pathlib import Path
import json
import os
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT.parent/'MCP-RL-p03-339f26553b45'
POOL = ROOT.parent/'MCP-RL-w61-joint/work/w61/pool/jobs'
CLASS = ('never_settled','settled_held','resumed_not_stable','restabilized_held','restabilized_lost_again')
GATES = ('before','original_stop','settled','tail100','speed','progress','original','joint',
         'resumed','restabilized','entry_settled','recovery_both','entry_missing','lost_terminal',
         'step_proxy','tail_step_proxy')
MEASURES = ('before_m','requested_before_m','post_m','requested_post_m','speed_peak','speed_mean',
    'speed_std','speed_tv','forward_std','lateral_std','reversals','threshold_crossings','low_fraction',
    'last200_peak','last100_peak','last200_speed_rms','final_speed','path_m','net_m','max_departure_m',
    'signed_forward_m','signed_side_m','abs_side_m','endpoint_ref_error_m','yaw_change_rad','end_yaw_error_rad',
    'yaw_rate_rms','foot_xy_path_mean_m','foot_z_range_max_m','foot_vertical_travel_mean_m','joint_speed_rms',
    'tail_foot_z_range_max_m','lift_return_cycles','first_stable_ms','first_remotion_ms','first_restable_ms',
    'first_stable_to_release_ms','last_overspeed_to_release_ms','stable_tail_ms','restart_speed_ms',
    'post_position_m','post_lateral_m','post_path_m','post_progress_shortfall_m')
RULE = dict(hz=50,stable='speed XY <=0.05 m/s at 11 consecutive endpoints, span 200ms; last 100ms uses 6 endpoints',
    time='stop [a,b), b is restart. First stability timestamps are confirmation endpoints relative to a. '
         'Events relative to release use negative times before b and zero at the last stopped endpoint.',
    remotion='first >0.05 m/s after confirmed stop. Re-stability requires another full 11 samples.',
    motion='pre/post 50 decisions projected along integrated command yaw >=0.5 requested distance. '
           'Recovery speed >=0.8 requested on 11 consecutive endpoints in first 75 decisions.',
    path='XY path is sum of endpoint increments from pose[a-1]. Net displacement is endpoint chord. '
         'Endpoint reference includes all commanded motion before the stop. Signed side is left of command yaw.',
    oscillation='Speed TV is sum of absolute speed increments. Forward sign changes exclude abs(speed)<=0.01 m/s.',
    feet='Go2 FK sphere centers, pose and encoders only. A cycle is a within-stop local rise >=10 mm and '
         'subsequent descent >=10 mm from its peak. Tail activity uses >=10mm vertical range. '
         'Kinematics only. No foot force, actual contact, support or step attribution.',
    paired='Same case index, opposite external cues and turn. Initial state and physical parameters remain shared.',
    denominator='Retain all scheduled stops. Incomplete trial gates are false. Class and continuous statistics only on complete histories.')


def check(v,msg):
    if not v:
        raise ValueError(msg)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False,mask,False].astype(int))).reshape(-1,2)


def feet(q):
    # Exact same sphere center geometry as p03.map_readout, rotated by the logged root quaternion.
    a,b,c = np.moveaxis(q[:,7:19].reshape(-1,4,3),2,0)
    sign = np.array([1.,-1.,1.,-1.])
    x = np.array([.1934,.1934,-.1934,-.1934])-.213*(np.sin(b)+np.sin(b+c))-.002*np.cos(b+c)
    z = -.213*(np.cos(b)+np.cos(b+c))+.002*np.sin(b+c)
    y = sign*(.0465+.0955*np.cos(a))-np.sin(a)*z
    p = np.stack((x,y,sign*.0955*np.sin(a)+np.cos(a)*z),2)
    quat = q[:,3:7]/np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    axis = quat[:,None,1:]
    temp = 2*np.cross(axis,p)
    return q[:,None,:3]+p+quat[:,None,:1]*temp+np.cross(axis,temp)


def cycles(z):
    low = high = z[0]
    lifted = False
    count = 0
    for h in z[1:]:
        if lifted:
            high = max(h,high)
            if high-h>=.01:
                count += 1
                low,lifted = h,False
        else:
            low = min(h,low)
            if h-low>=.01:
                high,lifted = h,True
    return count


def summarize(r,select):
    mask = select & r['scheduled']
    ok = mask & r['full']
    def quant(name):
        y = r[name][ok]
        y = y[np.isfinite(y)]
        if not len(y):
            return None
        return dict(n=len(y),median=float(np.median(y)),p95=float(np.percentile(y,95)))
    counts = {k:int((mask&r[k]).sum()) for k in GATES}
    classes = {name:int(np.sum(ok&(r['class_id']==i))) for i,name in enumerate(CLASS)}
    check(sum(classes.values())==int(ok.sum()),'missing class')
    return dict(cases=int(select.sum()),scheduled=int(mask.sum()),complete=int(ok.sum()),
                incomplete=int((mask&~r['full']).sum()),counts=counts,classes=classes,
                conditional={k:quant(k) for k in MEASURES},
                end100_not200=int(np.sum(ok&r['tail100']&~r['settled'])),
                lost_despite_entry_restart=int(np.sum(ok&r['lost_terminal']&r['before']&r['recovery_both'])),
                body_stable_foot_proxy=int(np.sum(ok&r['settled']&r['tail_step_proxy'])))


def analyze(x):
    """Return per-world arrays and JSON-safe aggregates. Input is a dict or np.load archive."""
    pose,vel,req,turn = (x[k] for k in ('pose','vel','request','omega'))
    first,reason,stop,restart,groups = (x[k] for k in ('first','reason','stop','restart','groups'))
    T,N = req.shape
    check(T>=75 and N%len(groups)==0 and turn.shape==(T,N) and pose.shape==(T,N,19)
          and vel.shape==(T,N,18) and stop.shape==restart.shape==first.shape==reason.shape==(N,),
          'command panel format')
    check(np.array_equal(first==T,reason==0) and np.all((first>=0)&(first<=T)) and
          np.array_equal(stop>=0,restart>=0),'termination mask')
    heading = np.cumsum(turn*.02,axis=0)
    fwd = vel[:,:,0]*np.cos(heading)+vel[:,:,1]*np.sin(heading)
    speed = np.linalg.norm(vel[:,:,:2],axis=2)
    cue = x['cue']
    q0 = x['q0']
    r = {k:np.zeros(N,dtype=bool) for k in GATES}
    r.update({k:np.full(N,np.nan) for k in MEASURES})
    r.update(first=first,reason=reason,scheduled=stop>=0,full=first==T,stop=stop,restart=restart,
             class_id=np.full(N,-1,dtype=int),groups=groups,group_id=np.arange(N)//(N//len(groups)),
             mirror_id=np.full(N,-1,dtype=int),leg_cycles=np.full((N,4),-1,dtype=int))
    for j in np.flatnonzero(r['scheduled']):
        a,b = int(stop[j]),int(restart[j])
        check(50<=a and a+11<=b<=T-75 and np.all(req[a:b,j]==0) and np.all(req[a-50:a,j]>0)
              and np.all(req[b:b+75,j]>0) and np.all(cue[b:b+8,j]==1),'stop or restart schedule')
        if not r['full'][j]:
            continue
        check(np.isfinite(pose[:,j]).all() and np.isfinite(vel[:,j]).all(),'nonfinite survivor')
        v = speed[a:b,j]
        slow = v<=.05
        plateaus = [(int(l),int(h)) for l,h in runs(slow) if h-l>=11]
        tail = bool(slow[-11:].all())
        before = fwd[a-50:a,j].sum()
        after = fwd[b:b+50,j].sum()
        pre_ref = req[a-50:a,j].sum()
        post_ref = req[b:b+50,j].sum()
        enough = fwd[b:b+75,j]>=.8*req[b:b+75,j]
        event = next((int(l)+11 for l,h in runs(enough) if h-l>=11),None)
        resumed = bool(plateaus and plateaus[0][1]<len(v))
        again = len(plateaus)>=2
        r['class_id'][j] = (0 if not plateaus else 1 if not resumed else 2 if not again else 3 if tail else 4)
        if plateaus:
            r['first_stable_ms'][j] = 20*(plateaus[0][0]+11)
            r['first_stable_to_release_ms'][j] = r['first_stable_ms'][j]-20*(b-a)
        if resumed:
            r['first_remotion_ms'][j] = 20*(plateaus[0][1]+1)
        if again:
            r['first_restable_ms'][j] = 20*(plateaus[1][0]+11)
        over = np.flatnonzero(~slow)
        if len(over):
            r['last_overspeed_to_release_ms'][j] = 20*(int(over[-1])+1-len(v))
        tail_samples = len(v)-int(over[-1])-1 if len(over) else len(v)
        if event is not None:
            r['restart_speed_ms'][j] = 20*event
        q = pose[a-1:b,j].astype(float)
        xyz = feet(q)
        dz = np.diff(xyz[:,:,2],axis=0)
        foot_paths = np.linalg.norm(np.diff(xyz[:,:,:2],axis=0),axis=2).sum(0)
        cycle = np.array([cycles(z) for z in xyz[:,:,2].T])
        r['leg_cycles'][j] = cycle
        diff = q[:,:2]-q[0,:2]
        psi = heading[a,j]
        direction = np.array([np.cos(psi),np.sin(psi)])
        side = np.array([-direction[1],direction[0]])
        w,xq,y,z = q[:,3:7].T
        yaw = np.unwrap(np.arctan2(2*(w*z+xq*y),1.-2*(y*y+z*z)))
        target = q0[j,:2]+.02*np.array([np.sum(req[:b,j]*np.cos(heading[:b,j])),
                                        np.sum(req[:b,j]*np.sin(heading[:b,j]))])
        along = fwd[a:b,j]
        signed = np.sign(along[np.abs(along)>.01])
        end = pose[b-1:b+50,j,:2].astype(float)
        dp = np.diff(end,axis=0)
        angle = heading[b:b+50,j]
        dx = dp[:,0]*np.cos(angle)+dp[:,1]*np.sin(angle)
        dy = -dp[:,0]*np.sin(angle)+dp[:,1]*np.cos(angle)
        clip = np.ptp(xyz[-11:,:,2],axis=0).max()
        gate = dict(before=before>=.5*pre_ref,original_stop=bool(plateaus),settled=tail,
                    tail100=slow[-6:].all(),speed=event is not None,progress=after>=.5*post_ref,
                    resumed=resumed,restabilized=again,entry_missing=before<.5*pre_ref,
                    lost_terminal=bool(plateaus) and not tail,step_proxy=bool(cycle.sum()),tail_step_proxy=clip>=.01)
        gate['recovery_both'] = gate['speed'] and gate['progress']
        gate['original'] = gate['original_stop'] and gate['recovery_both']
        gate['entry_settled'] = gate['before'] and tail
        gate['joint'] = gate['entry_settled'] and gate['recovery_both']
        value = dict(before_m=.02*before,requested_before_m=.02*pre_ref,post_m=.02*after,requested_post_m=.02*post_ref,
            speed_peak=v.max(),speed_mean=v.mean(),speed_std=v.std(),speed_tv=np.abs(np.diff(v)).sum(),
            forward_std=along.std(),lateral_std=(vel[a:b,j,:2]@side).std(),reversals=np.count_nonzero(np.diff(signed)),
            threshold_crossings=np.count_nonzero(np.diff(slow)),low_fraction=slow.mean(),
            last200_peak=v[-11:].max(),last100_peak=v[-6:].max(),last200_speed_rms=np.sqrt(np.mean(v[-11:]**2)),
            final_speed=v[-1],path_m=np.linalg.norm(np.diff(diff,axis=0),axis=1).sum(),
            net_m=np.linalg.norm(diff[-1]),max_departure_m=np.linalg.norm(diff,axis=1).max(),
            signed_forward_m=diff[-1]@direction,signed_side_m=diff[-1]@side,abs_side_m=abs(diff[-1]@side),
            endpoint_ref_error_m=np.linalg.norm(q[-1,:2]-target),yaw_change_rad=yaw[-1]-yaw[0],
            end_yaw_error_rad=np.arctan2(np.sin(yaw[-1]-psi),np.cos(yaw[-1]-psi)),
            yaw_rate_rms=np.sqrt(np.mean(vel[a:b,j,5]**2)),foot_xy_path_mean_m=foot_paths.mean(),
            foot_z_range_max_m=np.ptp(xyz[:,:,2],axis=0).max(),foot_vertical_travel_mean_m=np.abs(dz).sum(0).mean(),
            joint_speed_rms=np.sqrt(np.mean(vel[a:b,j,6:]**2)),tail_foot_z_range_max_m=clip,
            lift_return_cycles=cycle.sum(),stable_tail_ms=max(0,tail_samples-1)*20,
            post_position_m=dx.sum(),post_lateral_m=dy.sum(),post_path_m=np.linalg.norm(dp,axis=1).sum(),
            post_progress_shortfall_m=max(0.,.01*post_ref-.02*after))
        for k,val in {**gate,**value}.items():
            r[k][j] = val
    index = np.arange(N)
    strata = {str(name):summarize(r,r['group_id']==i) for i,name in enumerate(groups)}
    mirror = {}
    for i,name in enumerate(groups):
        name = str(name)
        if not name.endswith('_left') or name[:-5]+'_right' not in groups:
            continue
        l = index[r['group_id']==i]
        rr = index[r['group_id']==list(groups).index(name[:-5]+'_right')]
        for arr,sign in ((req,1),(turn,-1),(cue,1)):
            check(np.array_equal(arr[:,l],sign*arr[:,rr]),'unmatched mirrored commands')
        check(np.array_equal(stop[l],stop[rr]) and np.array_equal(restart[l],restart[rr]),'different mirror timing')
        r['mirror_id'][l],r['mirror_id'][rr] = rr,l
        good = r['full'][l]&r['full'][rr]&r['scheduled'][l]
        ll,rx = l[good],rr[good]
        def paired(k,sign):
            return float(np.median(np.abs(r[k][ll]-sign*r[k][rx]))) if len(ll) else None
        mirror[name[:-5]] = dict(pairs=len(l),complete_stops=len(ll),scheduled=int(r['scheduled'][l].sum()),
            opposite_side_residual_m=paired('signed_side_m',-1),opposite_yaw_residual_rad=paired('yaw_change_rad',-1),
            path_difference_m=paired('path_m',1),settled_discordant=int((r['settled'][ll]!=r['settled'][rx]).sum()),
            strict_left_only=int((r['joint'][l]&~r['joint'][rr]).sum()),
            strict_right_only=int((r['joint'][rr]&~r['joint'][l]).sum()))
    total = summarize(r,index>=0)
    return r,dict(total=total,groups=strata,mirror=mirror,class_names=CLASS,definitions=RULE,
                  duration_ms={str(int(t)*20):summarize(r,(restart-stop)==t) for t in np.unique((restart-stop)[r['scheduled']])})


def main(arm,seed,epoch):
    from p03 import cmd_post as post
    tag = f'{arm}-{seed}-{epoch}'
    check(os.getenv('CODEX_HOOK')=='0' and os.getenv('W61_SLOTS') and tag in post.load_plan(),'unregistered task')
    job = 'P03-dev-E09eval-'+tag
    lease = POOL/(job+'.json')
    ticket = post.read(lease)
    check(ticket['state']=='ended' and ticket['exit_code']==0 and ticket['job']==job and
          Path(ticket['runtime'])==TRAIN and ticket['command'][1:]==['-B','-u','-m','p03.cmd_eval',arm,seed,epoch,
          '--train-root',str(TRAIN)],'lease identity')
    directory = TRAIN/'work/p03'/job
    old = post.read(directory/'summary.json')
    f = directory/'commands.npz'
    check(old['ok'] and old['id']==job and old['source_files']['source']==post.E09 and
          old['checkpoint_update']==int(epoch) and old['seed']==int(seed) and old['arm']==arm and
          old['panels']['commands']['artifact_sha256']==post.sha(f),'commands identity')
    with np.load(f,allow_pickle=False) as z:
        x = {k:z[k] for k in ('vel','pose','q0','request','omega','stop','restart','cue','first','reason','groups')}
    r,summary = analyze(x)
    baseline = post.derive(x)
    for k in ('before','settled','speed','progress','joint','original_stop','original','scheduled','full'):
        check(np.array_equal(baseline[k],r[k]),'E09 post mismatch '+k)
    for group,s in summary['groups'].items():
        orig = old['panels']['commands']['summary'][group]
        check(s['counts']['original_stop']==orig.get('stopped',0) and s['counts']['original']==orig.get('stop_and_restart',0),
              'E09 original mismatch')
    key = 'P03-dev-E09stable-'+tag
    output = ROOT/'work/p03'/key
    output.mkdir(exist_ok=False)
    archive = output/'cases.npz'
    np.savez_compressed(archive,**r)
    summary.update(id=key,source=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
              prior=job,lease_sha256=post.sha(lease),commands_sha256=old['panels']['commands']['artifact_sha256'],
              cases_sha256=post.sha(archive),prior_sha256=post.sha(directory/'summary.json'),
              original_counts=post.report(baseline,np.ones(len(r['full']),bool))['counts'],
              ok=True,passed=False,new_physics=0,updates=0,**post.FLAGS)
    post.save(output/'summary.json',summary)
    print(json.dumps(summary['total'],allow_nan=False))


if __name__=='__main__':
    main(*sys.argv[1:])
