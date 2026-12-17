"""Counterfactual CPU attribution on two real first-update Go2 probe archives.

python -B tools/rf_signal_paths.py ANCHOR DONOR --output FILE

The actor, critic, auxiliary network and log standard deviation start from
the actual captured parameters. Counterfactuals freeze the anchor's states,
raw actions and minibatches. This is not a replay of subsequent rollouts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.rf_train_compare import check, load_probe, read_run, sha, stats


def learner(initial):
    """Parameter order from p07/gait.py. No new weights enter the update."""
    import torch
    from torch import nn
    def net(out):
        return nn.Sequential(nn.Linear(45,128), nn.ELU(), nn.Linear(128,128), nn.ELU(), nn.Linear(128,out))
    actor, critic = net(12), net(1)
    aux = nn.Sequential(nn.Linear(140,96), nn.ELU(), nn.Linear(96,6))
    logstd = nn.Parameter(torch.zeros(12))
    params = [*actor.parameters(), *critic.parameters(), logstd, *aux.parameters()]
    cursor = 0
    with torch.no_grad():
        for p in params:
            p.copy_(initial[cursor:cursor+p.numel()].reshape_as(p))
            cursor += p.numel()
    check(cursor == len(initial), "wrong_initial_shape")
    return actor, critic, aux, logstd, params


def reconstruct(z, plan, q0, v0):
    """The first 32 decisions precede any scheduled stop or truncation."""
    import torch
    from p03.cmd_common import DT, PHASE, observation
    from p06.train import command, channels
    check(not z["done"].any() and (plan[:,3] >= 32).all(), "early_termination_or_stop")
    q, v = q0, v0
    previous = v[:,3:6].clone()
    last = torch.zeros((512,12))
    gyro = torch.zeros(512)
    phase = plan[:,7].clone()
    _, critic, *_ = learner(z["initial"])
    xs, values = [], []
    with torch.no_grad():
        for j in range(33):
            cmd = command(plan,torch.full((512,),j,dtype=torch.long))
            g, feedback = channels("keep_avg",v[:,3:6],previous,last)
            x = observation(q[:,7:]-q0[:,7:],v[:,6:],g,gyro,feedback,cmd,phase,"track")
            xs.append(x)
            values.append(critic(x).flatten())
            if j == 32:
                break
            previous = v[:,3:6].clone()
            q, v = z["q"][j], z["v"][j]
            last = z["raw"][j].tanh()
            gyro.add_(DT*(v[:,5]-cmd[:,1]))
            phase.add_(PHASE)
    # No resets: V(s_t) for t>0 was evaluated immediately before each transition.
    # Use its recorded GPU value. The initial V(s_0) must be regenerated.
    old = torch.cat([values[0][None,:], z["bootstrap"][:-1]])
    return dict(x=torch.stack(xs[:-1]), old=old, cpu_boot=torch.stack(values[1:]))


def advantages(reward, boot, old):
    import torch
    adv = torch.zeros_like(old[0])
    ret = []
    for j in reversed(range(32)):
        adv = reward[j]+.99*boot[j]-old[j]+.99*.95*adv
        ret.append(adv+old[j])
    values = torch.stack(ret[::-1])
    a = values-old
    return (a-a.mean())/(a.std()+1e-8), values


def replay(z, *, reward, boot, old, labels, cfg, recorded=False):
    import torch
    from torch import nn
    from torch.distributions import Normal
    from p03.cmd_common import mirror_indices
    from p07.objectives import curvature
    actor, critic, aux, logstd, params = learner(z["initial"])
    optimizer = torch.optim.Adam(params, lr=cfg["lr"], eps=1.e-5)
    scale = torch.tensor(cfg["action_scale"], dtype=torch.float32)
    ix, sign = mirror_indices("cpu")
    def distribution(x):
        return Normal(actor(x), logstd.exp(), validate_args=False)
    with torch.no_grad():
        lp = torch.cat([distribution(x).log_prob(a).sum(1) for x,a in zip(z["x"],z["raw"])])
    adv, values = (z["adv"], z["returns"]) if recorded else advantages(reward, boot, old)
    out = dict(adv=adv, returns=values)
    adv, values = adv.flatten(), values.flatten()
    x, a, labels = (t.flatten(0,1) for t in (z["x"], z["raw"], labels))
    done = z["done"].flatten()
    for i,ids in enumerate(z["ids"]):
        obs = x[ids]
        policy = distribution(obs)
        ratio = (policy.log_prob(a[ids]).sum(1)-lp[ids]).exp()
        surrogate = -torch.minimum(ratio*adv[ids],ratio.clamp(.8,1.2)*adv[ids]).mean()
        vloss = (critic(obs).flatten()-values[ids]).square().mean()
        reflected = obs[:,ix]*sign
        symmetry = (actor(reflected).tanh()-policy.mean.tanh()[:,ix[:12]]*sign[:12]).square().mean()
        pred = aux(torch.cat([actor[:-1](obs),a[ids].tanh()],1))
        prediction = (pred-labels[ids]).square().mean()
        loss = surrogate+.5*vloss-.002*policy.entropy().sum(1).mean()+0.*symmetry
        loss = loss+.30*prediction+.25*curvature(actor,x,ids,done,512,scale)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if i == 0:
            out["first_unclipped"] = torch.cat([p.grad.detach().flatten() for p in params])
        nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
    check(i == 31 and all(int(optimizer.state[p]["step"]) == 32 for p in params), "adam_clock")
    out["update"] = torch.cat([p.detach().flatten() for p in params])-z["initial"]
    for k in ("exp_avg", "exp_avg_sq"):
        out[k] = torch.cat([optimizer.state[p][k].flatten() for p in params])
    return out


def measurements(left, right, n_actor, include_moments=False):
    keys = ["adv", "returns", "first_unclipped", "update"]
    if include_moments:
        keys.extend(["exp_avg","exp_avg_sq"])
    def one(a,b):
        r = stats(a.numpy(),b.numpy())
        return {k:r[k] for k in ("changed","max_abs","left_norm","right_norm","delta_norm","relative","cosine")}
    rows = {k:one(left[k],right[k]) for k in keys}
    rows["actor_update"] = one(left["update"][:n_actor],right["update"][:n_actor])
    rows["actor_gradient"] = one(left["first_unclipped"][:n_actor],right["first_unclipped"][:n_actor])
    rows["adv_sign_flips"] = int(((left["adv"]>0) != (right["adv"]>0)).sum())
    return rows


def analyze(paths, base):
    import numpy as np
    import torch
    sys.path.insert(0,str(ROOT / "scripts"))
    from p06.train import draw
    from p03.cmd_common import digest
    from robofidelity.rf_train import inputs
    cfg, _ = inputs(base)
    records = [read_run(p)["meta"] for p in paths]
    a, b = records
    check(a["result_sha256"] != b["result_sha256"], "same_run")
    for k in ("initial","seed","arm","source_sha256","stack_sha256"):
        check(a[k] == b[k], "unmatched_"+k)
    check(a["probe_sha256"] and b["probe_sha256"], "missing_probes")
    z = [{k:torch.from_numpy(v) for k,v in load_probe(path,a["initial"]["initial_sha256"]).items()}
         for path in paths]
    left, right = z
    check(torch.equal(left["ids"],right["ids"]), "different_minibatches")
    index = torch.arange(512)
    plan = draw(index,torch.zeros_like(index),a["seed"])
    check(digest(plan) == a["initial"]["schedule_sha256"], "cpu_schedule_mismatch")
    source, = base.glob("MCP-RL-p01-runtime/**/trajectory.npz")
    with np.load(source, allow_pickle=False) as file:
        x = torch.tensor(file["control"][0,1:38],dtype=torch.float32)
    q0,v0 = (v.expand(512,-1).contiguous() for v in (x[:19],x[19:]))
    check(digest(q0,v0) == a["initial"]["initial_state_sha256"], "wrong_initial_state")
    for trial in z:
        trial.update(reconstruct(trial,plan,q0,v0))
    actor = learner(left["initial"])[0]
    n_actor = sum(p.numel() for p in actor.parameters())
    def signals(t):
        return dict(reward=t["reward"], boot=t["bootstrap"], old=t["old"], labels=t["labels"])
    original, donor = signals(left), signals(right)
    swap = (0. if a["arm"] == "band" else 1.6)*(right["swap"]-left["swap"])
    conditions = dict(
        reward=dict(reward=donor["reward"]),
        only_swap=dict(reward=original["reward"]+swap),
        reward_without_swap=dict(reward=donor["reward"]-swap),
        only_labels=dict(labels=donor["labels"]),
        only_boot=dict(boot=donor["boot"]),
        old_and_boot=dict(old=donor["old"],boot=donor["boot"]),
        reward_boot_labels=dict(reward=donor["reward"],boot=donor["boot"],labels=donor["labels"]),
        all_signals=donor,
        all_signals_without_swap=dict(donor,reward=donor["reward"]-swap))
    anchor = replay(left, **original, cfg=cfg)
    other = replay(right, **donor, cfg=cfg)
    result = dict(schema="rf-signal-paths-1", script=sha(__file__),
                  torch_cpu=str(torch.__version__), numpy=np.__version__,
                  seed=a["seed"], arm=a["arm"], initial=a["initial"], solvers=[a["solver"],b["solver"]],
                  result_sha256=[x["result_sha256"] for x in records],
                  probe_sha256=[x["probe_sha256"] for x in records],
                  worlds=512, decisions=16384, adam_steps=32, minibatch=2048, actor_parameters=n_actor,
                  swap_mismatches=int((left["swap"]!=right["swap"]).sum()),
                  observed_gpu=measurements(left,right,n_actor,True),
                  observed_cpu=measurements(anchor,other,n_actor,True),
                  reconstruction={}, substitutions={})
    for label, trial, recomputed in (("anchor",left,anchor),("donor",right,other)):
        result["reconstruction"][label] = dict(
            bootstrap=stats(trial["bootstrap"].numpy(),trial["cpu_boot"].numpy()),
            gpu_vs_cpu=measurements(trial,recomputed,n_actor,True),
            gpu_vs_cpu_recorded_targets=measurements(
                trial,replay(trial,**signals(trial),cfg=cfg,recorded=True),n_actor,True))
    for label, changes in conditions.items():
        changed = replay(left, **dict(original,**changes), cfg=cfg)
        m = measurements(anchor,changed,n_actor)
        for key in ("first_unclipped","update","actor_update"):
            take = slice(None,n_actor) if key=="actor_update" else slice(None)
            field = "update" if key=="actor_update" else key
            ref = (other[field]-anchor[field])[take]
            delta = (changed[field]-anchor[field])[take]
            relation = stats(ref.numpy(),delta.numpy())
            m[key]["delta_cosine_to_observed_cpu"] = relation["cosine"]
            m[key]["residual_relative_to_observed_cpu"] = relation["relative"]
        result["substitutions"][label] = m
    result["scope"] = [
        "CPU first update at frozen anchor observations, raw actions and minibatches. No new physics or future rollouts.",
        "The donor CPU control uses its own reconstructed observations and raw actions.",
        "GAE uses the initial CPU critic, recorded prior GPU bootstrap values thereafter, gamma .99 and lambda .95.",
        "No termination in either first rollout. Every arm retains auxiliary prediction and curvature.",
        "GPU-vs-CPU controls use the GPU vector as reference. Substitutions use the CPU anchor as reference.",
        "First gradient is pre-clipping. Update spans 32 Adam steps. Actor excludes logstd.",
        "Differences include reconstruction and arithmetic error. Substitution effects need not add."
    ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("anchor",type=Path)
    p.add_argument("donor",type=Path)
    p.add_argument("--assets",type=Path,default=Path(os.getenv("RF_FIXTURE_ROOT",ROOT/"assets/go2")))
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = analyze((args.anchor,args.donor), args.assets.resolve())
    payload = json.dumps(result, sort_keys=True, allow_nan=False, separators=(",",":"))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x", encoding="utf8") as f:
        f.write(payload+"\n")
    print("CPU", result["solvers"], "GPU actor relative", result["observed_gpu"]["actor_update"]["relative"],
          "CPU actor relative", result["observed_cpu"]["actor_update"]["relative"], "sha256",sha(args.output))


if __name__ == "__main__":
    main()
