"""Matched 8015 CPU closed-loop diagnostics under training-family commands."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT/"data/rf_policy_rollout/summary.json"
PATHWAYS = ROOT/"data/rf_policy_rollout/pathways.json"
FRESH = ROOT/"data/rf_policy_rollout/fresh.json"
sys.path[:0] = [str(ROOT/d) for d in ("tools", "scripts", "studies/adaptive", ".")]
from tools import rf_long_inputs as weights
from robofidelity.rf_train import inputs, require

NOISE = (71051, 71052, 71053)
T = 600
N = 32
FRONT = (2, 5)


def jobs(group="main"):
    if group != "main":
        if group == "fresh":
            yield "fixed-8015", "det", None
        extra = (("sample", "sample_front", "sample_rest") if group == "fresh" else
                 ("left", "right", "first50", "after50"))
        for rule in ("motor", "feedback", *extra):
            for seed in NOISE:
                yield "fixed-8015", rule, seed
        return
    for name in ("stock-8015", "fixed-8015"):
        yield name, "det", None
        yield name, "mean", None
        for seed in NOISE:
            yield name, "sample", seed
        if name == "fixed-8015":
            for suffix in ("front", "rest"):
                yield name, "mean_"+suffix, None
                for seed in NOISE:
                    yield name, "sample_"+suffix, seed


def action(mu, std, rule, noise, nodes, coeff):
    if rule == "det":
        return mu.tanh()
    if rule.startswith("sample"):
        variant = (mu + std*noise).tanh()
    else:
        # float64 integration and return the same float32 interface as the policy.
        variant = (((mu.double() + nodes*std.double()).tanh())*coeff).sum(0).float()
    if rule.endswith("_front"):
        y = mu.tanh()
        y[:, FRONT] = variant[:, FRONT]
        return y
    if rule.endswith("_rest"):
        variant[:, FRONT] = mu[:, FRONT].tanh()
    return variant


def channels(tick, mu, std, rule, noise, nodes, coeff):
    """Dissociate the action driving the model from the previous-action channel."""
    if rule in ("motor", "feedback", "left", "right", "first50", "after50"):
        y = action(mu, std, "sample_front", noise, nodes, coeff)
        if rule == "motor":
            return y, mu.tanh()
        if rule == "feedback":
            return mu.tanh(), y
        if rule in ("left", "right"):
            quiet = 5 if rule == "left" else 2
            y[:, quiet] = mu[:, quiet].tanh()
        if (rule == "first50" and tick >= 50) or (rule == "after50" and tick < 50):
            y = mu.tanh()
    else:
        y = action(mu, std, rule, noise, nodes, coeff)
    return y, y


def execute(job):
    name, rule, seed = job
    model, initial = fx.fresh()
    net, std = networks[name]
    plan = schedules
    data = [mj.MjData(model) for _ in range(N)]
    for d in data:
        d.qpos[:] = initial[:19]
        d.qvel[:] = initial[19:]
    body = model.body("trunk").id
    q0 = torch.tensor(initial[:19])
    q = q0.expand(N, 19)
    v = torch.tensor(initial[19:]).expand(N, 18)
    scale = torch.tensor(cfg["action_scale"], dtype=torch.float32)
    lo, hi = torch.tensor(model.actuator_ctrlrange.T, dtype=torch.float32)
    jl, jh = torch.tensor(model.jnt_range[model.actuator_trnid[:, 0]].T, dtype=torch.float32)
    gyro = torch.zeros(N)
    last = torch.zeros(N, 12)
    prev = v[:, 3:6].clone()
    phase = plan[:, 7].clone()
    nodes, coeff = np.polynomial.hermite.hermgauss(32)
    nodes = torch.from_numpy(nodes*np.sqrt(2))[:, None, None]
    coeff = torch.from_numpy(coeff/np.sqrt(np.pi))[:, None, None]
    samples = None if seed is None else torch.randn((T, N, 12), generator=torch.Generator().manual_seed(seed))
    first, reason = torch.full((N,), T), torch.zeros(N, dtype=torch.int64)
    terminal_pose = torch.zeros(N, 4)
    t0 = hashlib.sha256()
    traj = hashlib.sha256()
    rows = []
    with torch.no_grad():
        for t in range(T):
            live = reason == 0
            if not live.any():
                break
            cmd = fx.command(plan, torch.full((N,), t))
            obs = fx.observation(q[:, 7:]-q0[7:], v[:, 6:], .5*(v[:, 3:6]+prev), gyro,
                                 last, cmd, phase, "track")
            if t == 0:
                t0.update(obs.numpy().tobytes())
            mu = net(obs)
            a, feedback = channels(t, mu, std, rule, None if seed is None else samples[t], nodes, coeff)
            target = q0[7:] + a*scale
            target[:, ::3] += plan[:, 6, None]
            require(torch.equal(target, target.clamp(lo, hi)), "unexpected clip")
            previous = v[:, 3:6].clone()
            for j in np.flatnonzero(live.numpy()):
                d = data[j]
                d.ctrl[:] = target[j].numpy()
                d.xfrc_applied[body, 2] = -float(plan[j, 5])
                mj.mj_step(model, d, nstep=100)
            q = torch.tensor(np.stack([d.qpos for d in data]), dtype=torch.float32)
            v = torch.tensor(np.stack([d.qvel for d in data]), dtype=torch.float32)
            require(torch.isfinite(q).all() and torch.isfinite(v).all(), "nonfinite state")
            up = 1 - 2*(q[:, 4].square()+q[:, 5].square())
            low = q[:, 2] < .12
            tilt = up < .36
            bad = ((q[:, 7:] < jl) | (q[:, 7:] > jh)).any(1)
            done = live & (low | tilt | bad)
            first[done] = t
            reason[done] = (low.long() + 2*tilt.long() + 4*bad.long())[done]
            # World-z components of the chassis x, y and z axes.
            w, x, y, z = q[:, 3:7].unbind(1)
            attitude = torch.stack([q[:, 2], 2*(x*z-w*y), 2*(y*z+w*x), up], 1)
            terminal_pose[done] = attitude[done]
            if t in (0, 44, 99, 149, 199, 299, 599):
                rows.append(dict(t=t, n=int(live.sum()), mean=attitude[live].mean(0).tolist(),
                                 min_height=float(q[live, 2].min()), min_up=float(up[live].min())))
            traj.update(torch.cat([q, v, a], 1)[live].numpy().tobytes())
            phase += fx.PHASE
            gyro += .02*(v[:, 5]-cmd[:, 1])
            prev, last = previous, feedback
    warning = sum(w.number for d in data for w in d.warning)
    fell = (reason & 3) != 0
    row = dict(name=name, rule=rule, seed=seed, first=first.tolist(), bits=reason.tolist(),
               fell=int(fell.sum()), joint=int(((reason & 4) != 0).sum()), warnings=warning,
               before_stop=int((fell & (first < plan[:, 3])).sum()),
               before_restart=int((fell & (first < plan[:, 4])).sum()),
               terminal_pose=terminal_pose.tolist(), snapshots=rows, initial_obs=t0.hexdigest(),
               trace=traj.hexdigest(), noise_sha256=None if seed is None else hashlib.sha256(samples.numpy().tobytes()).hexdigest())
    print(name, rule, seed, row["fell"], row["joint"], row["warnings"], flush=True)
    return row


def run(workers, group):
    global torch, np, fx, mj, cfg, networks, schedules
    os.environ.update(CODEX_HOOK="0", CUDA_VISIBLE_DEVICES="-1", PROBE_POLICY="coupled",
                      RF_FIXTURE_ROOT=str(ROOT/"assets/go2"), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    import collect as fx
    torch, np, mj = fx.torch, fx.np, fx.mj
    cfg, _ = inputs(ROOT/"assets/go2")
    manifest = weights.read(weights.TABLE)
    weights.validate(manifest)
    idx = torch.arange(N)
    schedule_seed = 921705 if group == "fresh" else 8015
    schedules = fx.draw(idx, torch.ones_like(idx), schedule_seed)
    networks, hashes = {}, {}
    nn = torch.nn
    for row in manifest["models"]:
        if row["seed"] != 8015:
            continue
        require(weights.verified(row, torch) == row, "checkpoint identity")
        cp = torch.load(weights.OUT/row["file"], weights_only=True, map_location="cpu")
        net = nn.Sequential(nn.Linear(45, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, 12))
        net.load_state_dict(cp["actor"])
        networks[row["name"]] = (net.eval(), cp["logstd"].exp())
        hashes[row["name"]] = row["checkpoint"]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork")) as pool:
        results = list(pool.map(execute, jobs(group)))
    require(len({r["initial_obs"] for r in results}) == 1, "different initial observation")
    return dict(schema="rf.policy.rollout.v1", torch=str(torch.__version__), numpy=np.__version__, mujoco=mj.__version__,
                xml=fx.fx.XML_SHA, initial=fx.fx.TRAJECTORY_SHA, checkpoints=hashes, n=N, t=T, serial=1,
                schedule_seed=schedule_seed, plan=schedules.tolist(), results=results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--save", action="store_true")
    p.add_argument("--group", choices=("main", "pathways", "fresh"), default="main")
    args = p.parse_args()
    result = run(args.workers, args.group)
    path = {"main": FILE, "pathways": PATHWAYS, "fresh": FRESH}[args.group]
    if args.save:
        path.parent.mkdir(exist_ok=True)
        with path.open("x", encoding="utf8", newline="\n") as stream:
            json.dump(result, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
    else:
        from replay import compare
        compare(result, json.loads(path.read_bytes()))
