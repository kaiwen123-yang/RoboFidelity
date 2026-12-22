"""Compare tools/rf_wide.py with the frozen learner before any long run. Works on CPU or CUDA, 4.2.0 stack.

1. schedule   every world's command plan equals p06.train.draw for its own seed
2. weights    a slot starts from the weights the frozen net() code gives for that seed
3. update     32 Adam steps on random rollouts, batched slots against nn.Sequential, clip_grad_norm_ and torch Adam
4. physics    one 20 ms action per step size against MuJoCo C in double precision

    CODEX_HOOK=0 python -B tools/rf_wide_check.py OUT.json [--device cuda]
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts")]
import numpy as np
import torch as t
from torch import nn
from torch.distributions import Normal
from tools import rf_wide as wide


def schedule(device):
    from p06.train import draw
    seeds = (970001, 8011, 968116)
    index = t.arange(512, device=device)
    worst = 0
    for turn in (0, 1, 7):
        serial = t.full((512*len(seeds),), turn, device=device)
        ours = wide.draw(index.repeat(len(seeds)), serial, t.tensor(seeds, device=device).repeat_interleave(512))
        ref = t.cat([draw(index, serial[:512], s) for s in seeds])
        worst += int((ours != ref).sum())
    wide.check(worst == 0, "schedules differ")
    return dict(compared=3*ours.numel(), different=worst)


def reference(seed, device):
    """The frozen initialisation, with .cuda() written as .to(device)."""
    t.manual_seed(seed)
    if device.type == "cuda":
        t.cuda.manual_seed_all(seed)

    def net(out):
        a = nn.Sequential(nn.Linear(45, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, out)).to(device)
        nn.init.orthogonal_(a[-1].weight, gain=.01 if out == 12 else 1.)
        nn.init.zeros_(a[-1].bias)
        return a
    actor, critic = net(12), net(1)
    std = nn.Parameter(t.full((12,), -.9, device=device))
    aux = nn.Sequential(nn.Linear(140, 96), nn.ELU(), nn.Linear(96, 6)).to(device)
    return actor, critic, std, aux


def frozen_update(nets, x, raw, lp, adv, value, label, done, orders, worlds, scale):
    """Loss, clipping and optimiser of scripts/p07/gait.py, coupled treatment, one policy."""
    from p07.objectives import curvature
    actor, critic, std, aux = nets
    params = [*actor.parameters(), *critic.parameters(), std, *aux.parameters()]
    opt = t.optim.Adam(params, lr=wide.LR, eps=wide.EPS)
    for order in orders:
        for ids in order.split(len(x)//wide.BATCHES):
            obs = x[ids]
            pol = Normal(actor(obs), std.exp(), validate_args=False)
            ratio = (pol.log_prob(raw[ids]).sum(1)-lp[ids]).exp()
            loss = -t.minimum(ratio*adv[ids], ratio.clamp(.8, 1.2)*adv[ids]).mean()
            loss = loss+.5*(critic(obs).flatten()-value[ids]).square().mean()-.002*pol.entropy().sum(1).mean()
            loss = loss+.30*(aux(t.cat([actor[:-1](obs), raw[ids].tanh()], 1))-label[ids]).square().mean()
            loss = loss+.25*curvature(actor, x, ids, done, worlds, scale)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            opt.step()
    return params


def learner(device, slots=3, worlds=32):
    seeds = [970001+k for k in range(slots)]
    bank = wide.Bank(slots, device)
    gens = [bank.assign(k, s)[0] for k, s in enumerate(seeds)]
    nets = [reference(s, device) for s in seeds]
    start = max(float((bank.p[i][k]-q).abs().max()) for k, n in enumerate(nets)
                for i, q in enumerate([*n[0].parameters(), *n[1].parameters(), n[2], *n[3].parameters()]))
    wide.check(start == 0, "initial weights differ")
    g = t.Generator(device=device).manual_seed(11)
    rand = lambda *s: t.randn(s, device=device, generator=g)
    R = wide.ROLL
    x = rand(slots, R, worlds, 45)
    with t.no_grad():
        mu = bank.run("actor", x.reshape(slots, -1, 45)).reshape(slots, R, worlds, 12)
        old = bank.run("critic", x.reshape(slots, -1, 45)).reshape(slots, R, worlds)
        noise = rand(slots, R, worlds, 12)
        raw = mu+noise*bank.std()[:, None, None]
        lp = Normal(mu, bank.std()[:, None, None], validate_args=False).log_prob(raw).sum(3)
    reward, boot, label = rand(slots, R, worlds)+2, rand(slots, R, worlds)*3, rand(slots, R, worlds, 6)
    term = rand(slots, R, worlds) > 2.3
    done = term | (rand(slots, R, worlds) > 2.2)
    scale = t.tensor([.18, .32, .4]*4, device=device)
    states = [k.get_state() for k in gens]
    pool = SimpleNamespace(s=slots, w=worlds, bank=bank, gen=gens, device=device, sim=SimpleNamespace(scale=scale))
    wide.Pool.learn(pool, [x, raw, lp, old, reward, term, done, boot, label, None, None])
    gap = rel = 0.
    for k, n in enumerate(nets):
        adv = t.zeros(worlds, device=device)
        ret = t.empty(R, worlds, device=device)
        for j in range(R-1, -1, -1):
            adv = reward[k, j]+.99*boot[k, j]*(~term[k, j])-old[k, j]+.99*.95*adv*(~done[k, j])
            ret[j] = adv+old[k, j]
        ret = ret.flatten()
        adv = ret-old[k].flatten()
        adv = (adv-adv.mean())/(adv.std()+1e-8)
        clone = t.Generator(device=device)
        clone.set_state(states[k])
        orders = [t.randperm(R*worlds, device=device, generator=clone) for _ in range(wide.EPOCHS)]
        before = [p.detach().clone() for p in (*n[0].parameters(), *n[1].parameters(), n[2], *n[3].parameters())]
        params = frozen_update(n, x[k].flatten(0, 1), raw[k].flatten(0, 1), lp[k].flatten(), adv, ret, label[k].flatten(0, 1),
                               done[k].flatten(), orders, worlds, scale)
        for i, (q, b) in enumerate(zip(params, before)):
            gap = max(gap, float((bank.p[i][k]-q).abs().max()))
            rel = max(rel, float((bank.p[i][k]-q).norm()/(q-b).norm()))
    wide.check(rel < 2e-2, f"update differs from the frozen learner by {rel}")
    return dict(slots=slots, worlds=worlds, adam_steps=int(bank.step[0]), initial_max_difference=start, final_max_difference=gap,
                largest_relative_update_difference=rel)


def physics(device, steps=(.2, .4, .5, 1., 2.), n=16):
    import mujoco as mj
    from p08 import v3_solver_test as fx
    base = Path(os.environ.get("RF_FIXTURE_ROOT", ROOT/"assets/go2"))
    rows = {}
    for dt in steps:
        a = SimpleNamespace(dt=dt, integrator="euler", tolerance=1e-8, determinism="constraint", nconmax=32, allow_slow=False)
        sim = wide.Plant(n, a, device)
        native, _ = fx.fixture_data(base, mj)
        native.opt.timestep = dt/1000.
        g = t.Generator().manual_seed(3)
        act = (t.randn((8, n, 12), generator=g)*.35).tanh().to(device)
        zero = t.zeros(n, device=device)
        ds = [mj.MjData(native) for _ in range(n)]
        for d in ds:
            d.qpos[:], d.qvel[:] = sim.q0.cpu().numpy(), sim.v0.cpu().numpy()
        pos = vel = load = 0.
        impulse = 0.
        flip = count = 0
        first = None
        feet = [native.geom(k).id for k in ("FL", "FR", "RL", "RR")]
        for j in range(8):
            sim.step(act[j], zero, zero)
            u = (sim.neutral+sim.scale*act[j]).clamp(sim.lo, sim.hi).cpu().numpy()
            f = np.zeros((10, n, 4))
            for i, d in enumerate(ds):
                d.ctrl[:] = u[i]
                for h in range(10):
                    mj.mj_step(native, d, nstep=sim.sub)
                    six = np.zeros(6)
                    for c in range(d.ncon):
                        k = d.contact[c]
                        for z, side in ((int(k.geom[1]), 1), (int(k.geom[0]), -1)):
                            if z in feet:
                                mj.mj_contactForce(native, d, c, six)
                                f[h, i, feet.index(z)] += side*(six[:3]@k.frame.reshape(3, 3))[2]
            q = np.array([d.qpos for d in ds])
            v = np.array([d.qvel for d in ds])
            pos = max(pos, float(np.abs(sim.q.cpu().numpy()-q).max()))
            vel = max(vel, float(np.abs(sim.v.cpu().numpy()-v).max()))
            obs=sim.trace.cpu().numpy()
            wide.check(np.isfinite(obs).all() and np.isfinite(f).all() and np.isfinite(q).all() and np.isfinite(v).all(),"nonfinite reference")
            err=np.abs(obs-f)
            load=max(load,float(err.max()))
            impulse=max(impulse,float(np.abs((obs-f).sum(0)*.002).max()))
            changed=(obs>0)!=(f>0)
            count+=int(changed.size)
            flip+=int(changed.sum())
            if first is None and changed.any():
                tick,world,foot=map(int,np.argwhere(changed)[0])
                first=dict(action=j,tick=tick,world=world,foot=foot,device_N=float(obs[tick,world,foot]),cpu_N=float(f[tick,world,foot]))
        rows[str(dt)] = dict(actions=8, worlds=n, single_kernel_solve=sim.fast, max_position=pos, max_velocity=vel,max_foot_force_N=load,max_feedback_impulse_gap_Ns=impulse,
                             positive_force_disagreements=flip,observations=count,first_disagreement=first)
        wide.check(pos < 2e-3, f"trajectory at {dt} ms leaves the CPU reference: {pos}")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    a = p.parse_args()
    wide.check(os.getenv("CODEX_HOOK") == "0" and not a.out.exists(), "CODEX_HOOK=0 and a new report file")
    dev = t.device(a.device)
    t.set_num_threads(1)
    r = dict(schema="rf.wide.check.v1", device=a.device, program=wide.digest(wide.__file__), schedule=schedule(dev), learner=learner(dev))
    print(json.dumps(r["schedule"]), json.dumps(r["learner"]), flush=True)
    r["physics"] = physics(dev)
    r["scope"]="Learner and position preflight. Force diagnostics do not establish physical equivalence."
    r["passed"] = True
    wide.save(a.out, r)
    print(json.dumps(r["physics"], indent=1))
