"""Paired fixed-policy interventions on Go2. Fall diagnostics only, no retuning."""
import argparse
from pathlib import Path
import json
import os
import time
from unittest.mock import patch

import numpy as np
import rf_long_eval as ev

GROUPS = ("turn", "short", "long", "load", "bias", "combo")
SETS = {
    "screen": ("fixed", "stock", "clean", "straight_only", "no_turn", "no_stop",
               "gh", "gh_front", "gh_other", "noise25", "noise50", "noise100",
               "scale90", "scale110", "smooth", "zero_heading"),
    "replicate": ("fixed", "stock", "gh", "noise25", "noise50", "noise100", "stock_noise100")
}


def prepare(case, m):
    x = {k: v.copy() for k,v in m.items()}
    if case in ("clean","straight_only"):
        for k in ("down_N","bias","vy0"):
            x[k].fill(0)
    if case in ("no_turn","straight_only"):
        x["omega"].fill(0)
    if case in ("no_stop","straight_only"):
        x["request"][:] = x["request"][0]
        x["cue"].fill(0)
    return x


def transform(name, mu, std, eps, last, nodes, weights):
    import torch
    if name.startswith("gh"):
        avg = (torch.tanh(mu[...,None]+std[:,None]*nodes)*weights).sum(-1)
        keep = torch.tensor([2,5],device=mu.device)
        if name == "gh_front":
            a = mu.tanh()
            a[:,keep] = avg[:,keep]
            return a
        if name == "gh_other":
            avg[:,keep] = mu[:,keep].tanh()
        return avg
    if "noise" in name:
        return torch.tanh(mu + (int(name.split("noise")[1])/100.)*std*eps)
    if name.startswith("scale"):
        return (mu.tanh()*(int(name[5:])/100.)).clamp(-1,1)
    if name == "smooth":
        return .8*mu.tanh()+.2*last
    return mu.tanh()


def describe(values, first, reason, down, warnings):
    reached = first < 600
    t = first[reached]
    ids = np.flatnonzero(reached)
    fallen = (reason & 1) != 0
    times, cases = first[fallen], np.flatnonzero(fallen)
    def sample(k, offset=0):
        return values[k][np.maximum(0,times-offset), cases]
    def qs(v):
        return np.percentile(v,[0,25,50,75,100]).tolist() if len(v) else []
    h, up = sample("height"), sample("up")
    low, tilt = h < .12, up < .36
    if not (low | tilt).all():
        raise ValueError("fall threshold mismatch")
    out = dict(falls=int(fallen.sum()), completed=int((~reached).sum()), joint=int(((reason&2)!=0).sum()),
               nonfinite=int(((reason&4)!=0).sum()), warn_worlds=int((warnings & (np.arange(600)[:,None]<=first)).any(0).sum()),
               group_falls={k:int(v.sum()) for k,v in zip(GROUPS,fallen.reshape(6,64))},
               height_only=int((low & ~tilt).sum()), tilt_only=int((~low & tilt).sum()),
               both=int((low & tilt).sum()), fall_seconds=qs((times+1)*.02),
               first=first.tolist(), reason=reason.tolist(),
               first_fall_values={k:sample(k).round(6).tolist() for k in ("height","up","nose_down","roll_sine")},
               preceding_medians={str(i):{k:float(np.median(sample(k,i))) for k in values}
                                  for i in (50,25,10,5,1,0) if len(times) and times.min()>=i},
               early={str(i):{k:float(np.median(v[i-1,first>=i-1])) for k,v in values.items()}
                      for i in (25,50,75,100) if (first>=i-1).any()})
    return out


def run(a):
    import torch
    import mujoco, mujoco_warp, warp
    from p02x import gpu
    from p03 import cmd_common as c, cmd_eval
    from p04.e12_eval import schedule
    from p08.v3_solver_test import digest

    assert os.environ.get("CODEX_HOOK")=="0" and not os.getenv("W61_SLOTS")
    assert (mujoco.__version__,mujoco_warp.__version__,warp.__version__)==("4.0.0","4.0.0","1.20.0")
    warp.config.kernel_cache_dir=os.environ["WARP_CACHE_PATH"]
    warp.config.quiet=True
    torch.set_num_threads(1)
    base=ev.ROOT/"assets/go2"
    cfg, source=ev.inputs(base)
    models=ev.models(a.weights,[8015])
    names=SETS[a.study]
    width=384*len(names)
    with patch.object(cmd_eval,"PLAN",ev.ROOT/"data/restart_cross"):
        matrix=schedule("straight")
    inputs=[prepare(k,matrix) for k in names]
    def data(k):
        return torch.as_tensor(np.concatenate([x[k] for x in inputs],axis=-1),device="cuda",dtype=torch.float32)
    result=dict(schema="go2-8015-fall.v1",study=a.study,script=ev.sha(__file__),
                runner=ev.sha(ev.__file__),weights=[m for m,_ in models],source=source,
                device=torch.cuda.get_device_name(0),torch=str(torch.__version__),seed=a.seed,
                worlds_per_arm=384,steps=600,training_updates=0,solver="fixed",matrix=digest(matrix),
                quantiles=[0,25,50,75,100],arms={})
    start=time.perf_counter()
    with ev.physics(gpu,base,"fixed") as counts, torch.no_grad():
        sim=c.Plant(width,cfg)
        nets, stds={},{}
        for meta,state in models:
            key=meta["train"]
            nets[key]=c.net(12)
            nets[key].load_state_dict(state,strict=True)
            nets[key].eval()
            stds[key]=torch.load(a.weights/(meta["name"]+".pt"),map_location="cpu",weights_only=True)["logstd"].cuda().exp()
        x,w=np.polynomial.hermite.hermgauss(32)
        nodes,weights=[torch.tensor(v,device="cuda",dtype=torch.float32) for v in (np.sqrt(2)*x,w/np.sqrt(np.pi))]
        noise=torch.randn((600,384,12),generator=torch.Generator().manual_seed(a.seed)).cuda()
        sim.reset(torch.ones(width,dtype=torch.bool,device="cuda"))
        q,v=sim.q,sim.v
        assert not data("yaw0").any()
        v[:,1]+=data("vy0")
        prev=v[:,3:6].clone()
        phase=data("phases")
        cmd=torch.stack([data(k) for k in ("request","omega","cue")],2)
        bias,down=data("bias"),data("down_N")
        first=torch.full((width,),600,dtype=torch.long,device="cuda")
        why=torch.zeros(width,dtype=torch.int32,device="cuda")
        last=torch.zeros(width,12,device="cuda")
        heading=torch.zeros(width,device="cuda")
        history=[]
        alerts=[]
        for t in range(600):
            obs=c.observation(q[:,7:]-sim.neutral,v[:,6:],.5*(v[:,3:6]+prev),heading,last,cmd[t],phase,"track")
            prev.copy_(v[:,3:6])
            actions=[]
            for name,y in zip(names,obs.split(384),strict=True):
                key="stock" if name.startswith("stock") else "fixed"
                if name=="zero_heading":
                    y=y.clone()
                    y[:,27]=0
                actions.append(transform(name,nets[key](y),stds[key],noise[t],y[:,28:40],nodes,weights))
            action=torch.cat(actions)
            up,fall,bad,invalid,warning=sim.step(action,bias[t],down[t])
            heading+=c.DT*(v[:,5]-cmd[t,:,1])
            qw,qx,qy,qz=q[:,3:7].unbind(1)
            samples=dict(height=q[:,2],up=up,nose_down=2*(qw*qy-qx*qz),roll_sine=2*(qw*qx+qy*qz),
                         pitch_rate=v[:,4],roll_rate=v[:,3],speed=v[:,:2].norm(dim=1),
                         vertical_speed=v[:,2],front_calf=q[:,[9,12]].mean(1),
                         calf_target=sim.u[:,[2,5]].mean(1),action_delta=(action-last).norm(dim=1),
                         action_norm=action.norm(dim=1),heading_error=heading.abs())
            history.append(torch.stack(list(samples.values()),dim=1))
            alerts.append(warning!=0)
            last.copy_(action)
            phase+=c.PHASE
            failed=fall|bad|invalid
            mask=(first==600)&failed
            first[mask]=t
            why[mask]=(fall.int()+2*bad.int()+4*invalid.int())[mask]
            if bool(failed.any()):
                sim.reset(failed)
                heading[failed]=0.
                last[failed]=0.
                prev[failed]=v[failed,3:6]
            if (t+1)%100==0:
                print(t+1, (first<600).view(-1,384).sum(1).tolist(), flush=True)
        buf=torch.stack(history).cpu().numpy()
        assert np.isfinite(buf).all()
        warnings=torch.stack(alerts).cpu().numpy()
        for i,name in enumerate(names):
            sl=slice(i*384,(i+1)*384)
            y={k:buf[:,sl,j] for j,k in enumerate(samples)}
            r=describe(y,first[sl].cpu().numpy(),why[sl].cpu().numpy(),None,warnings[:,sl])
            r.update(input_hash=digest(inputs[i]),trace=digest(y))
            result["arms"][name]=r
        result["construction"]=counts
    result["elapsed_s"]=time.perf_counter()-start
    if a.raw:
        np.savez_compressed(a.raw,values=buf,fields=list(samples),arms=list(names),warning=warnings)
        result["raw_sha256"]=ev.sha(a.raw)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--raw",type=Path)
    p.add_argument("--study",choices=SETS,default="screen")
    p.add_argument("--seed",type=int,default=23017)
    a=p.parse_args()
    if a.out.exists() or (a.raw and a.raw.exists()) or not __debug__:
        p.error("need new paths and enabled assertions")
    r=run(a)
    with a.out.open("x") as file:
        json.dump(r,file,allow_nan=False,separators=(",",":"))
        file.write("\n")
