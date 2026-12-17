"""Fixed 8015 controller, direct simulation interventions on the two front knees.
No weights changed. Separate the effect of an executed action from the action
fed back to the network, and reflect the policy under the same command panel.
"""
import argparse
from pathlib import Path
import os
import json
import time
from unittest.mock import patch

import numpy as np
import rf_long_eval as ev
from rf_fall15 import describe

CORE = ("mean","all","front","others","plant_only","memory_only","left","right","rear")
EXTRA = ("mirror","sym","sym_knees","front25","front50","front75","front_first",
         "front_late","constant","same","opposite")


def run(args):
    import torch
    import mujoco, mujoco_warp, warp
    from p02x import gpu
    from p03 import cmd_common as c, cmd_eval
    from p04.e12_eval import schedule
    from p08.v3_solver_test import digest
    assert os.getenv("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS")
    assert (mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0")
    base=ev.ROOT/"assets/go2"
    cfg,src=ev.inputs(base)
    meta,state=ev.models(args.weights,[8015])[1]
    logs=torch.load(args.weights/"fixed-8015.pt",map_location="cpu",weights_only=True)["logstd"]
    names=CORE+(EXTRA if args.extra else ())
    with patch.object(cmd_eval,"PLAN",ev.ROOT/"data/restart_cross"):
        matrix=schedule("straight")
    torch.set_num_threads(1)
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    warp.config.quiet=True
    start=time.perf_counter()
    result=dict(seed=args.seed,study="front15",solver="fixed",input=meta,source=src,
                script=ev.sha(__file__),analysis=ev.sha(Path(__file__).with_name("rf_fall15.py")),
                matrix=digest(matrix),samples=600,n=384,arms={})
    with ev.physics(gpu,base,"fixed") as calls, torch.no_grad():
        n=len(names)*384
        sim=c.Plant(n,cfg)
        sim.reset(torch.ones(n,dtype=torch.bool,device="cuda"))
        actor=c.net(12).eval()
        actor.load_state_dict(state)
        s=logs.cuda().exp()
        eps=torch.randn((600,384,12),generator=torch.Generator().manual_seed(args.seed)).cuda()
        ix,sign=c.mirror_indices("cuda")
        def arr(k):
            return torch.as_tensor(matrix[k],device="cuda",dtype=torch.float32)
        phase=arr("phases")
        cmd=torch.stack([arr(k) for k in ("request","omega","cue")],2)
        down,bias=[arr(k).repeat(1,len(names)) for k in ("down_N","bias")]
        q,v=sim.q,sim.v
        assert not matrix["yaw0"].any()
        v[:,1]+=arr("vy0").repeat(len(names))
        previous=v[:,3:6].clone()
        last=torch.zeros(n,12,device="cuda")
        heading=torch.zeros(n,device="cuda")
        first=torch.full((n,),600,dtype=torch.long,device="cuda")
        reason=torch.zeros(n,dtype=torch.int32,device="cuda")
        warnings=[]
        snapshots=[]
        flags={}
        for name,indices in {"front":[2,5],"left":[2],"right":[5],"rear":[8,11]}.items():
            flags[name]=torch.tensor([i in indices for i in range(12)],device="cuda")
        flags["others"]=~flags["front"]
        for t in range(600):
            x=c.observation(q[:,7:]-sim.neutral,v[:,6:],.5*(v[:,3:6]+previous),heading,last,
                            cmd[t].repeat(len(names),1),phase.repeat(len(names)),"track")
            previous.copy_(v[:,3:6])
            actions,feedback=[],[]
            for name,y in zip(names,x.split(384),strict=True):
                mu=actor(y)
                mean=mu.tanh()
                a=mean
                if name in ("mirror","sym","sym_knees"):
                    mirrored=actor(y[:,ix]*sign).tanh()[:,ix[:12]]*sign[:12]
                    a=mirrored if name=="mirror" else .5*(mean+mirrored)
                    if name=="sym_knees":
                        a=torch.where(flags["front"],a,mean)
                elif name!="mean":
                    e=eps[t]
                    if name=="constant":
                        e=eps[0]
                    if name in ("same","opposite"):
                        e=e.clone()
                        e[:,5]=e[:,2]*(1 if name=="same" else -1)
                    scale={"front25":.25,"front50":.50,"front75":.75,
                           "front_first":float(t<100),"front_late":float(t>=100)}.get(name,1.)
                    sample=(mu+scale*s*e).tanh()
                    a=sample if name=="all" else torch.where(flags.get(name,flags["front"]),sample,mean)
                actions.append(mean if name=="memory_only" else a)
                feedback.append(mean if name=="plant_only" else a)
            applied=torch.cat(actions)
            up,fall,bad,invalid,warn=sim.step(applied,bias[t],down[t])
            heading+=c.DT*(v[:,5]-cmd[t,:,1].repeat(len(names)))
            w,l,m,h=q[:,3:7].unbind(1)
            fields=dict(height=q[:,2],up=up,nose_down=2*(w*m-l*h),roll_sine=2*(w*l+m*h),
                        pitch_rate=v[:,4],roll_rate=v[:,3],speed=v[:,:2].norm(dim=1),
                        left_knee=q[:,9],right_knee=q[:,12],left_target=sim.u[:,2],right_target=sim.u[:,5])
            snapshots.append(torch.stack(list(fields.values()),dim=1))
            warnings.append(warn!=0)
            last.copy_(torch.cat(feedback))
            phase+=c.PHASE
            failed=fall|bad|invalid
            mask=(first==600)&failed
            first[mask]=t
            reason[mask]=(fall.int()+2*bad.int()+4*invalid.int())[mask]
            if bool(failed.any()):
                sim.reset(failed)
                previous[failed]=v[failed,3:6]
                heading[failed]=0.
                last[failed]=0.
            if (t+1)%100==0:
                print(t+1,(first<600).view(-1,384).sum(1).tolist(),flush=True)
        buf=torch.stack(snapshots).cpu().numpy()
        alerts=torch.stack(warnings).cpu().numpy()
        assert np.isfinite(buf).all()
        for i,name in enumerate(names):
            sl=slice(i*384,(i+1)*384)
            z={k:buf[:,sl,j] for j,k in enumerate(fields)}
            r=describe(z,first[sl].cpu().numpy(),reason[sl].cpu().numpy(),None,alerts[:,sl])
            r.update(trace=digest(z))
            result["arms"][name]=r
        result["calls"]=calls
    result["elapsed_s"]=time.perf_counter()-start
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--extra",action="store_true")
    args=p.parse_args()
    if args.out.exists() or not __debug__:
        p.error("expected fresh path, assertions on")
    result=run(args)
    with args.out.open("x") as f:
        json.dump(result,f,allow_nan=False,separators=(",",":"))
        f.write("\n")
