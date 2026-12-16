"""Rigid 500 Hz endpoint diagnostics. No simulator integration or policy update.
analyze(folder, output=None) writes work500.npz only to an explicit separate directory.
"""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
XML=ROOT.parent/"MCP-RL-w59/outputs/terrain_memory/simulation/tm-s1-go2-local-readiness-r12/w59-b3-a-original-e30-a01/model/G1-project-go2.xml"
LEGS=("FL","FR","RL","RR")
WINDOWS=("pre1","restart1","restart_plus_0p2_to_1p2","full")
GATES=("one_N","body_10pct","body_10pct_40ms","one_N_40ms")
DT=.002


def require(v,msg):
    if not v:
        raise ValueError(msg)


def sha(f):
    with f.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def model():
    import mujoco as mj
    pin=json.loads((ROOT/"experiments/terrain_memory/p02x/rigid.json").read_bytes())["xml_sha256"]
    require(sha(XML)==pin,"Go2 XML identity")
    m=mj.MjModel.from_xml_path(str(XML))
    j=m.actuator_trnid[:,0]
    g=np.array([m.geom(s).id for s in LEGS])
    require(m.nq==19 and m.nv==18 and m.nu==12 and m.opt.timestep==.0002 and
            np.array_equal(m.jnt_qposadr[j],np.arange(7,19)) and
            np.array_equal(m.jnt_dofadr[j],np.arange(6,18)) and
            np.allclose(m.jnt_axis[j],np.tile([[1,0,0],[0,1,0],[0,1,0]],(4,1))) and
            np.allclose(m.actuator_gear,np.tile([1.,0.,0.,0.,0.,0.],(12,1))) and
            np.all(m.actuator_trntype==int(mj.mjtTrn.mjTRN_JOINT)) and
            np.all(m.actuator_gaintype==int(mj.mjtGain.mjGAIN_FIXED)) and
            np.all(m.actuator_biastype==int(mj.mjtBias.mjBIAS_AFFINE)) and
            np.allclose(m.actuator_gainprm[:,0],60.) and
            np.allclose(m.actuator_biasprm[:,:3],[0.,-60.,-5.]) and
            np.all(m.jnt_limited[j]) and np.all(m.actuator_forcelimited) and np.all(m.actuator_ctrllimited),
            "unexpected joint/gear/actuator law")
    require(np.all(m.geom_type[g]==int(mj.mjtGeom.mjGEOM_SPHERE)) and np.allclose(m.geom_size[g,0],.022)
           and m.geom("floor").pos[2]==0. and np.allclose(m.opt.gravity,[0,0,-9.81]),"sphere or gravity")
    return m,g,pin


def sphere(q,v):
    """Exact center and instantaneous material point velocity at world offset (0,0,-r).
    Base translation is world-frame, free-joint angular velocity is body-frame.
    """
    a,b,c=np.moveaxis(q[:,7:].reshape(-1,4,3),2,0)
    da,db,dc=np.moveaxis(v[:,6:].reshape(-1,4,3),2,0)
    side=np.array([1.,-1.,1.,-1.])
    ca,sa=np.cos(a),np.sin(a)
    cb,sb=np.cos(b),np.sin(b)
    cc,sc=np.cos(b+c),np.sin(b+c)
    x=np.array([.1934,.1934,-.1934,-.1934])-.213*(sb+sc)-.002*cc
    z=-.213*(cb+cc)+.002*sc
    dx=-.213*(cb*db+cc*(db+dc))+.002*sc*(db+dc)
    dz=.213*(sb*db+sc*(db+dc))+.002*cc*(db+dc)
    p=np.stack((x,side*(.0465+.0955*ca)-sa*z,side*.0955*sa+ca*z),axis=2)
    dp=np.stack((dx,-side*.0955*sa*da-ca*da*z-sa*dz,side*.0955*ca*da-sa*da*z+ca*dz),axis=2)
    quat=q[:,3:7]/np.linalg.norm(q[:,3:7],axis=1,keepdims=True)
    axis=quat[:,None,1:]
    def world(r):
        u=2*np.cross(axis,r)
        return r+quat[:,None,:1]*u+np.cross(axis,u)
    base=v[:,None,3:6]
    vc=v[:,None,:3]+world(dp+np.cross(base,p))
    omega=world(base+np.stack((da,ca*(db+dc),sa*(db+dc)),axis=2))
    vt=vc[:,:,:2].copy()
    vt[:,:,0]-=.022*omega[:,:,1]
    vt[:,:,1]+=.022*omega[:,:,0]
    return q[:,None,:3]+world(p),vt


def validate(m,g,q,v):
    import mujoco as mj
    d=mj.MjData(m)
    J=np.empty((3,m.nv))
    pos,velocity=sphere(q,v)
    dp=dv=0.
    for n in range(len(q)):
        d.qpos[:]=q[n]
        d.qpos[3:7]/=np.linalg.norm(d.qpos[3:7])
        d.qvel[:]=v[n]
        mj.mj_kinematics(m,d)
        mj.mj_comPos(m,d)
        mj.mj_camlight(m,d)
        # mj_fwdPosition refreshes geom_xpos without advancing physical time.
        mj.mj_fwdPosition(m,d)
        for k,foot in enumerate(g):
            center=d.geom_xpos[foot]
            mj.mj_jac(m,d,J,None,center-[0.,0.,.022],int(m.geom_bodyid[foot]))
            dp=max(dp,float(np.max(abs(center-pos[n,k]))))
            dv=max(dv,float(np.max(abs((J@v[n])[:2]-velocity[n,k]))))
    require(dp<1.e-6 and dv<1.e-5,"sphere position or contact Jacobian mismatch")
    return dict(states=len(q),feet_checked=4*len(q),max_center_error_m=dp,max_xy_error_m_s=dv)


def sustained(mask):
    # Causal completion: samples k-20,...,k all loaded. Never include a future sample.
    x=np.zeros_like(mask)
    bad=np.cumsum(~mask,axis=0,dtype=np.int32)
    x[20]=bad[20]==0
    x[21:]=bad[21:]==bad[:-21]
    return x


def quant(y):
    y=np.asarray(y,float)
    y=y[np.isfinite(y)]
    if not len(y):return dict(n=0)
    return dict(n=int(len(y)),mean=float(y.mean()),median=float(np.median(y)),p95=float(np.percentile(y,95)))


def analyze(folder, output=None):
    folder=Path(folder)
    m,g,pin=model()
    weight=float(m.body_mass.sum()*abs(m.opt.gravity[2]))
    j=m.actuator_trnid[:,0]
    qlim=m.jnt_range[j]
    ulim=m.actuator_ctrlrange
    tlim=m.actuator_forcerange
    with np.load(folder/"commands.npz",allow_pickle=False) as z:
        raw={k:z[k] for k in ("stop","restart","first","reason","request","omega","groups","q0","pose","vel")}
    ids=np.flatnonzero(raw["stop"]>=0)
    n=len(ids);T=6000
    require(n==320 and raw["request"].shape==(600,384) and
            np.array_equal(raw["first"]==600,raw["reason"]==0),"command population")
    start=10*raw["stop"][ids].astype(int)
    cue=10*raw["restart"][ids].astype(int)
    require(np.all(start>=500) and np.all(cue>start) and np.all(cue+600<=T),"window coverage")
    spans=np.stack((np.c_[start-500,start],np.c_[cue,cue+500],np.c_[cue+100,cue+600],
                    np.tile([0,T],(n,1))),axis=1)
    with np.load(folder/"native500.npz",allow_pickle=False) as z:
        use_torque="torque" in z.files
        if "dt" in z.files:require(abs(float(z["dt"])-DT)<1.e-9,"wrong sample period")
        samples={}
        keys=["qpos","qvel","ctrl","fz","warning"]+(["torque"] if use_torque else [])
        for k in keys:
            field=z[k]
            require(field.shape[:2]==(T,384),"native shape "+k)
            samples[k]=np.take(field,ids,axis=1)
            del field
    first=raw["first"][ids]
    full=first==600
    # Check only actual trajectories, never post-reset simulation.
    for k,name in (("qpos","pose"),("qvel","vel")):
        require(np.array_equal(samples[k][9::10,full],raw[name][:,ids[full]]),"50 Hz alignment "+k)
    finite=np.ones(n,bool)
    for k in keys:
        finite&=np.isfinite(samples[k]).reshape(T,n,-1).all((0,2))
    ok=full & finite
    ix=np.flatnonzero(ok)
    # If all trials fail, retain their denominator and return no continuous scores.
    checks=None
    if len(ix):
        col=np.resize(ix,64)
        ticks=np.linspace(0,T-1,len(col)).astype(int)
        checks=validate(m,g,samples["qpos"][ticks,col].astype(float),samples["qvel"][ticks,col].astype(float))
    heading=np.cumsum(raw["omega"][:,ids]*.02,axis=0)
    request=raw["request"][:,ids]
    group_id=ids//(384//len(raw["groups"]))
    results=dict(ids=ids,first=first,reason=raw["reason"][ids],full=full,valid=ok,
                 groups=raw["groups"],group_id=group_id,windows=np.array(WINDOWS),gates=np.array(GATES),
                 spans=spans,torque_recorded=use_torque)
    for key in ("work_J","positive_J","negative_abs_J","mean_abs_W","progress_m","expected_m","velocity_integral_m",
                "work_J_per_m","lateral_m","slip_mm","loaded_foot_s","mean_loaded_speed_m_s",
                "slip_m_per_m","normal_impulse_Ns","impulse_weighted_speed_m_s"):
        results[key]=np.full((n,4,4) if key in ("slip_mm","loaded_foot_s","mean_loaded_speed_m_s",
                    "slip_m_per_m","normal_impulse_Ns","impulse_weighted_speed_m_s") else (n,4),np.nan)
    for k in ("joint_out_ticks","control_out_ticks","torque_out_ticks","max_joint_excess_rad",
              "max_control_excess_rad","max_torque_excess_Nm","endpoint_pd_mae_Nm"):
        results[k]=np.full(n,np.nan)
    results["warning"]=np.any((samples["warning"].reshape(T,n)!=0)&
                     (np.arange(T)[:,None]<np.minimum((first+1)*10,T)),axis=0)
    for offset in range(0,len(ix),8):
        batch=ix[offset:offset+8]
        q,v,u,fz=(samples[k][:,batch].astype(float) for k in ("qpos","qvel","ctrl","fz"))
        pd=np.clip(m.actuator_gainprm[:,0]*u+m.actuator_biasprm[:,1]*q[:,:,7:]+m.actuator_biasprm[:,2]*v[:,:,6:],
                   tlim[:,0],tlim[:,1])
        torque=samples["torque"][:,batch].astype(float) if use_torque else pd
        results["endpoint_pd_mae_Nm"][batch]=np.mean(abs(torque-pd),axis=(0,2))
        for kind,value,limits,unit in (("joint",q[:,:,7:],qlim,"rad"),("control",u,ulim,"rad"),("torque",torque,tlim,"Nm")):
            excess=np.maximum(limits[:,0]-value,value-limits[:,1])
            results[kind+"_out_ticks"][batch]=(excess>1.e-6).any(2).sum(0)
            results["max_"+kind+"_excess_"+unit][batch]=np.maximum(0.,excess.max((0,2)))
        p=torque*v[:,:,6:]
        power=np.sum(np.abs(p),axis=2)
        positive=np.maximum(p,0).sum(axis=2)
        _,vt=sphere(q.reshape(-1,19),v.reshape(-1,18))
        slip=np.linalg.norm(vt,axis=2).reshape(T,len(batch),4)
        masks=(fz>=1.,fz>=weight*.1,sustained(fz>=weight*.1),sustained(fz>=1.))
        # Integrate along the requested heading. The heading at the end of
        # each 20 ms decision is shared with the original evaluator.
        hd=np.repeat(heading[:,batch],10,axis=0)
        fwd=np.stack((np.cos(hd),np.sin(hd)),axis=2)
        dx=np.diff(q[:,:,:2],axis=0,prepend=raw["q0"][ids[batch],:2][None].astype(float))
        along=np.sum(dx*fwd,axis=2)
        side=dx[:,:,1]*fwd[:,:,0]-dx[:,:,0]*fwd[:,:,1]
        vint=np.sum(v[:,:,:2]*fwd,axis=2)
        for local,i in enumerate(batch):
            for window,(a,b) in enumerate(spans[i]):
                sl=slice(a,b)
                work=float(power[sl,local].sum()*DT)
                pos=float(positive[sl,local].sum()*DT)
                metres=float(along[sl,local].sum())
                target=float(request[a//10:b//10,i].sum()*.02)
                require(target>0.,"no commanded forward progress")
                usable=metres>=.5*target and metres>1.e-3
                for k,x in dict(work_J=work,positive_J=pos,negative_abs_J=work-pos,mean_abs_W=work/((b-a)*DT),
                      progress_m=metres,expected_m=target,velocity_integral_m=vint[sl,local].sum()*DT,
                      work_J_per_m=work/metres if usable else np.nan,lateral_m=side[sl,local].sum()).items():
                    results[k][i,window]=x
                for gate,mask in enumerate(masks):
                    use=mask[sl,local]
                    secs=float(use.sum()*DT)
                    load=np.where(use,fz[sl,local],0.)
                    dist=float((slip[sl,local]*use).sum()*DT)
                    impulse=float(load.sum()*DT)
                    for k,x in dict(slip_mm=1000.*dist,loaded_foot_s=secs,normal_impulse_Ns=impulse,
                            mean_loaded_speed_m_s=dist/secs if secs>0 else np.nan,
                            slip_m_per_m=dist/metres if usable and secs>0 else np.nan,
                            impulse_weighted_speed_m_s=(slip[sl,local]*load).sum()*DT/impulse if impulse>0 else np.nan).items():
                        results[k][i,window,gate]=x

    def summarize(mask):
        valid=ok & mask
        reason=results["reason"][mask]
        out=dict(scheduled=int(mask.sum()),completed=int((full&mask).sum()),usable=int(valid.sum()),
            failed=int((mask&~full).sum()),nonfinite_on_complete=int((mask&full&~finite).sum()),
            fall=int(((reason&1)!=0).sum()),joint=int(((reason&2)!=0).sum()),
            nonfinite=int(((reason&4)!=0).sum()),warnings=int((results["warning"]&mask).sum()),windows={})
        for w,name in enumerate(WINDOWS):
            progress=results["progress_m"][:,w]
            meets=valid&np.isfinite(results["work_J_per_m"][:,w])
            row=dict(met_half_distance=int(meets.sum()),failed_or_degraded=int((mask&~meets).sum()),
                nonpositive=int((valid&(progress<=0)).sum()),positive_below_half=int((valid&(progress>0)&~meets).sum()),
                per_m_n=int(meets.sum()),gates={})
            for k in ("work_J","positive_J","negative_abs_J","mean_abs_W","progress_m","expected_m",
                      "velocity_integral_m","work_J_per_m","lateral_m"):
                row[k]=quant(results[k][valid,w])
            for jg,label in enumerate(GATES):
                gstats={k:quant(results[k][valid,w,jg]) for k in ("slip_mm","loaded_foot_s","normal_impulse_Ns",
                    "mean_loaded_speed_m_s","impulse_weighted_speed_m_s","slip_m_per_m")}
                gstats["without_load"]=int((results["loaded_foot_s"][valid,w,jg]==0).sum())
                row["gates"][label]=gstats
            out["windows"][name]=row
        return out
    summary=dict(all=summarize(np.ones(n,bool)),groups={str(raw["groups"][i]):summarize(group_id==i)
                    for i in np.unique(group_id)},xml_sha256=pin,body_weight_N=weight,legs=list(LEGS),
        pose_jacobian_validation=checks,torque_source="native actuator_force" if use_torque else "PD endpoint fallback",
        position_gain=m.actuator_gainprm[:,0].tolist(),velocity_bias=m.actuator_biasprm[:,2].tolist(),
        actuator_ctrlrange_rad=ulim.tolist(),joint_range_rad=qlim.tolist(),actuator_force_range_Nm=tlim.tolist(),
        bounds={k:quant(results[k][ok]) for k in ("joint_out_ticks","control_out_ticks","torque_out_ticks",
            "max_joint_excess_rad","max_control_excess_rad","max_torque_excess_Nm","endpoint_pd_mae_Nm")},
        scope="320 scheduled trials only, no post-reset histories. First termination drives exclusion from "
              "continuous summaries, all failures remain in scheduled counts. Out-of-bound ticks use >1e-6 in "
              "native units, maxima include all excess. Endpoint PD is a timing comparison only if torque exists.",
        sampling="500 Hz endpoint quadrature, dt=2ms. Absolute joint work sums abs(actuator force x joint "
                 "velocity) before integration. Last 0.2ms substep torque and Fz precede the pose endpoint. "
                 "No exact substep work or slip claim. Contact point is sphere center minus radius along world Z, "
                 "velocity includes absolute shin spin crossed with that offset. Slip sums distances over feet.",
        windows="1s before stop, [0,1)s and [0.2,1.2)s after release, then full 12s. Position increments "
                "projected on integrated commanded heading. J/m and slip/m need positive progress >= half requested. "
                "Zero-load slip distance is 0 with undefined per-loaded-time rates. 10% uses XML body weight "
                "without external load. 40ms requires 21 consecutive samples, including preceding history, "
                "and counts only from the confirmation sample onward.")
    if output is not None:
        out=Path(output).resolve()
        require(out!=folder.resolve() and folder.resolve() not in out.parents,"write outside source tree")
        out.mkdir(parents=True,exist_ok=True)
        fp=out/"work500.npz"
        require(not fp.exists(),"existing derived file")
        with fp.open("xb") as stream:
            np.savez_compressed(stream,**results)
        summary.update(artifact=str(fp),artifact_sha256=sha(fp))
    json.dumps(summary,allow_nan=False)
    return summary
