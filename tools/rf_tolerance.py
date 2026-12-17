"""One-action Newton tolerance interventions on frozen Go2 CPU trajectories.

CPU-only. No training, updates, network calls or GPU. See docs/rf-tolerance.md.
The branch names encode order of tolerance, never integration step size.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("straight", "immediate_turn", "delay_30")
BASE = "N8"
REF = "N12"


def variants():
    # The original line search uses tolerance * ls_tolerance as one factor.
    return {**{f"N{p}": (10.**-p, .01) for p in (12, 10, 7, 6, 4)},
            "N7fix": (1.e-7, .001), "N6fix": (1.e-6, .0001),
            "repeat": (1.e-8, .01), BASE: (1.e-8, .01)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("coupled", "peak"), required=True)
    p.add_argument("--worlds", type=int, default=16)
    p.add_argument("--steps", type=int, default=416)
    p.add_argument("--offset", type=int, default=0, help="first independent plan index")
    p.add_argument("--out", type=Path, required=True, help="new JSON report")
    p.add_argument("--raw", type=Path, help="optional local NPZ for learning analysis")
    a = p.parse_args()
    require(a.worlds > 0 and a.worlds % 4 == 0 and a.offset >= 0 and 0 < a.steps <= 600, "panel size")
    for path, suffix in ((a.out, ".json"), (a.raw, ".npz")):
        if path is not None:
            require(path.suffix == suffix and not path.exists(), f"expected new {suffix}: {path}")
            path.parent.mkdir(parents=True, exist_ok=True)
    return a


def solve(model, data, scratch, state, feet, restore):
    """Read niter on *every* physical step. Exclude 10 endpoint probes."""
    n = len(data)
    hist = np.zeros((n, 100), dtype="u1")
    forces = np.empty((10, n, 4), dtype="f4")
    xy = np.empty((10, n, 2), dtype="f4")
    impulse = np.zeros(n)
    neval = np.zeros(n, dtype="i4")
    buf = np.empty(state.shape[1])
    spec = int(mj.mjtState.mjSTATE_INTEGRATION)
    for j, d in enumerate(data):
        if restore:
            mj.mj_setState(model, d, state[j], spec)
        iterations = d.solver_niter
        evaluations = d.solver.neval
        constraint = d.qfrc_constraint
        for tick in range(100):
            mj.mj_step(model, d)
            require(d.nisland <= 1, "Go2 must have at most one constraint island")
            count = int(iterations[0]) if d.nefc else 0
            hist[j, tick] = count
            if count:
                neval[j] += int(evaluations[:count].sum())
            # Vertical free-base generalized constraint impulse on the actual grid.
            impulse[j] += constraint[2] * model.opt.timestep
            if tick % 10 == 9:
                u = tick // 10
                xy[u, j] = d.qvel[:2]
                mj.mj_getState(model, d, buf, spec)
                mj.mj_setState(model, scratch, buf, spec)
                mj.mj_forward(model, scratch)
                forces[u, j] = fixture.force(model, scratch, feet)
    q = torch.tensor(np.stack([d.qpos for d in data]), dtype=torch.float32)
    v = torch.tensor(np.stack([d.qvel for d in data]), dtype=torch.float32)
    return q, v, torch.from_numpy(xy), torch.from_numpy(forces), hist, impulse, neval


def collect(a):
    actor, critic, _, ls = fixture.nets()
    model, initial = fixture.fresh()
    require(model.opt.ls_tolerance == .01 and model.opt.solver == mj.mjtSolver.mjSOL_NEWTON
            and model.opt.cone == mj.mjtCone.mjCONE_ELLIPTIC and not mj.mj_isSparse(model),
            "unexpected solver")
    m = {k: copy.copy(model) for k in variants()}
    for k, (tol, line) in variants().items():
        m[k].opt.tolerance, m[k].opt.ls_tolerance = tol, line
    for k in m:
        require((m[k].opt.tolerance, m[k].opt.ls_tolerance) == variants()[k], "wrong tolerance")
    feet = {model.geom(name).id: i for i, name in enumerate(("FL", "FR", "RL", "RR"))}
    n = a.worlds
    trunk = model.body("trunk").id
    parent = [mj.MjData(model) for _ in range(n)]
    branch = [mj.MjData(model) for _ in range(n)]
    for d in parent:
        d.qpos[:] = initial[:19]
        d.qvel[:] = initial[19:]
    scratch, kine = mj.MjData(model), mj.MjData(model)
    spec = int(mj.mjtState.mjSTATE_INTEGRATION)
    state = np.empty((n, mj.mj_stateSize(model, spec)))
    idx = torch.arange(a.offset, a.offset + n)
    ids = 2 * idx  # avoid mirrored schedules
    plan = fixture.draw(ids, torch.zeros_like(ids), 602617)
    task = idx % 3
    plan[:, 9] = torch.tensor([1000., 0., 30.])[task]
    # Counterfactual commands follow p06.command. No artificial training timeout.
    # Per-world noise stays independent of panel size and data ordering.
    noise = torch.stack([torch.randn((a.steps, 12), generator=torch.Generator().manual_seed(902617 + j))
                         for j in idx.tolist()], dim=1)
    q0 = torch.tensor(initial[:19])
    q = q0.expand(n, 19)
    v = torch.tensor(initial[19:]).expand(n, 18)
    previous = v[:, 3:6].clone()
    ref = q[:, :2].clone()
    phase = plan[:, 7].clone()
    gyro, heading, last = torch.zeros(n), torch.zeros(n), torch.zeros(n, 12)
    scale = torch.tensor([.18, .32, .4] * 4)
    lo, hi = torch.tensor(model.actuator_ctrlrange.T, dtype=torch.float32)
    jl, jh = torch.tensor(model.jnt_range[model.actuator_trnid[:, 0]].T, dtype=torch.float32)
    history, shaping = fixture.Evidence(n, "cpu"), fixture.Rewards(n, "cpu")
    saved = {}

    def add(**items):
        for name, value in items.items():
            saved.setdefault(name, []).append(np.asarray(value).copy())

    t0 = time.monotonic()
    for t in range(a.steps):
        cmd = fixture.command(plan, torch.full((n,), t))
        nx = fixture.command(plan, torch.full((n,), t + 1))
        speed, omega, cue = cmd.unbind(1)
        stopped = speed == 0
        obs = fixture.observation(q[:, 7:] - q0[7:], v[:, 6:], .5 * (v[:, 3:6] + previous),
                                  gyro, last, cmd, phase, "track")
        old = critic(obs).flatten()
        raw = actor(obs) + noise[t] * ls.exp()
        act = raw.tanh()
        ctrl = q0[7:] + act * scale
        ctrl[:, ::3] += plan[:, 6, None]
        ctrl = ctrl.clamp(lo, hi)
        kin = []
        for j, d in enumerate(parent):
            d.ctrl[:] = ctrl[j].numpy()
            d.xfrc_applied[trunk, 2] = -float(plan[j, 5])
            mj.mj_getState(model, d, state[j], spec)
            kine.qpos[:], kine.qvel[:] = d.qpos, d.qvel
            kin.append(fixture.predict_inputs(model, kine, feet))
        add(obs=obs, raw=raw, old=old, state=state, stop=stopped, cue=cue, kin=kin,
            prev_force=history.hist[-1], hist_min=history.hist.amin(0), hist_mean=history.hist.mean(0),
            last_sign=history.last, held=shaping.held, speed0=v[:, :2].norm(dim=1))
        heading += .02 * omega
        c, s = heading.cos(), heading.sin()
        ref += .02 * torch.stack([speed*c, speed*s], 1)
        phasen = phase + fixture.PHASE
        prev = v[:, 3:6].clone()
        hs, sg, held = history.hist.clone(), history.last.clone(), shaping.held.clone()
        for k, model_k in m.items():
            live = k == BASE
            nq, nv, xy, f, count, impulse, neval = solve(
                model_k, parent if live else branch, scratch, state, feet, not live)
            up = 1. - 2*(nq[:, 4].square() + nq[:, 5].square())
            terminal = (nq[:, 2] < .12) | (up < .36) | ((nq[:, 7:] < jl) | (nq[:, 7:] > jh)).any(1)
            err = ((c*nv[:, 0] + s*nv[:, 1]) - speed).abs()
            lat = -s*nv[:, 0] + c*nv[:, 1]
            delta = nq[:, :2] - ref
            cross = -s*delta[:, 0] + c*delta[:, 1]
            w, x, y, z = nq[:, 3:7].unbind(1)
            yaw = torch.atan2(2*(w*z + x*y), 1. - 2*(y*y + z*z))
            # Frozen tracking loss and bonus from studies/adaptive/collect.py.
            reward = (1.8*torch.exp(-24*err.square()) + .60*up + .52*torch.exp(-6*(nv[:, 5]-omega).square())
                      - .55*(1.-torch.exp(-42*lat.square())) - .30*(1.-torch.exp(-10*cross.square()))
                      - .35*(1.-torch.exp(-8*(yaw-heading).square())) - .25*lat.square()
                      - .02*nv[:, 3:5].square().sum(1) - 20*(nq[:, 2]-.29).square()
                      - .008*(last-act).square().sum(1) - .0003*nv[:, 6:].square().sum(1) - 5.*terminal.float())
            history.hist.copy_(hs)
            history.last.copy_(sg)
            shaping.held.copy_(held)
            lab, _, swap, _ = history.read(f, ~stopped)
            bonus, locked = shaping.compute(stopped, xy, swap, terminal)
            if a.mode == "peak":
                sq = xy.square().sum(-1)
                bonus += .35*(torch.exp(-160*sq.amax(0))-torch.exp(-160*sq.mean(0)))*stopped*(~terminal)
            reward += bonus
            gyron = gyro + .02*(nv[:, 5]-omega)
            xnext = fixture.observation(nq[:, 7:]-q0[7:], nv[:, 6:], .5*(nv[:, 3:6]+prev),
                                        gyron, act, nx, phasen, "track")
            boot = critic(xnext).flatten()
            values = dict(q=nq, v=nv, lab=lab, sw=swap, lk=locked, term=terminal, r=reward, boot=boot,
                          td=reward + .99*boot*(~terminal) - old, count=count, neval=neval,
                          force=f.transpose(0, 1), impulse=impulse)
            add(**{k + key: val for key, val in values.items()})
            if live:
                q, v, gyro, previous, last, phase = nq, nv, gyron, prev, act, phasen
        if (t+1) % 64 == 0:
            print(a.mode, t+1, round(time.monotonic()-t0, 2), "s", flush=True)
    warnings = sum(w.number for d in [*parent, *branch, scratch, kine] for w in d.warning)
    data = {k: np.stack(v) for k, v in saved.items()}
    data.update(ids=ids.numpy(), plan=plan.numpy(), task=task.numpy(), noise=noise.numpy(), ls=ls.numpy())
    require(all(np.isfinite(v).all() for v in data.values()), "nonfinite observations")
    return data, warnings, time.monotonic()-t0


def report(z, a, warnings, elapsed):
    n, steps = a.worlds, a.steps
    times = np.arange(steps)[:, None]
    mask = (times + np.arange(n)[None, :]) % 4 == 0
    require((mask.sum(axis=1) == n//4).all(), "quota")
    fields = [k[len(BASE):] for k in z if k.startswith(BASE)]
    repeated = {key: int(np.count_nonzero(z["repeat"+key] != z[BASE+key])) for key in fields}
    for key in fields:
        z["mix"+key] = np.where(mask.reshape(mask.shape + (1,)*(z[BASE+key].ndim - 2)),
                               z[BASE+key], z["N6"+key])
    arms = [*variants(), "mix"]

    def stats(k):
        it = z[k+"count"]
        return dict(newton=int(it.sum()), neval=int(z[k+"neval"].sum()),
                    histogram=np.bincount(it.ravel()).tolist(), at_cap=int((it == 100).sum()),
                    swaps=int(z[k+"sw"].sum()), locked=int(z[k+"lk"].sum()), terminal=int(z[k+"term"].sum()))

    def event(k, r):
        return ((z[k+"sw"] != z[r+"sw"]) | (z[k+"lk"] != z[r+"lk"]) |
                (z[k+"lab"][..., 4:] != z[r+"lab"][..., 4:]).any(-1) |
                (z[k+"term"] != z[r+"term"]))

    def compare(k, r):
        force = np.abs(z[k+"force"] - z[r+"force"]).max(axis=(2, 3))
        vel = np.linalg.norm(z[k+"v"] - z[r+"v"], axis=2)
        pos = np.linalg.norm(z[k+"q"][..., :3] - z[r+"q"][..., :3], axis=2)
        impulse = np.abs(z[k+"impulse"] - z[r+"impulse"])
        td = np.abs(z[k+"td"] - z[r+"td"])
        it = z[k+"count"].sum(axis=2).astype("i4") - z[r+"count"].sum(axis=2)
        changed = event(k, r)
        t, j = np.unravel_index(np.argmax(td), td.shape)
        return dict(swap=int((z[k+"sw"] != z[r+"sw"]).sum()),
                    locked=int((z[k+"lk"] != z[r+"lk"]).sum()),
                    support=int((z[k+"lab"][..., 4:] != z[r+"lab"][..., 4:]).any(-1).sum()),
                    terminal=int((z[k+"term"] != z[r+"term"]).sum()), any_event=int(changed.sum()),
                    less_equal_more=[int((it < 0).sum()), int((it == 0).sum()), int((it > 0).sum())],
                    per_task={name: dict(actions=int((z["task"] == i).sum()) * steps,
                                         events=int(changed[:, z["task"] == i].sum()),
                                         td_sum=float(td[:, z["task"] == i].sum(dtype="f8")))
                              for i, name in enumerate(TASKS)},
                    abs_mean_p99_max={name: [float(arr.mean(dtype="f8")), float(np.quantile(arr, .99)), float(arr.max())]
                                      for name, arr in dict(td=td, force_N=force, impulse_Ns=impulse,
                                                            pos_m=pos, velocity=vel).items()},
                    max_td_example=dict(t=int(t), id=int(z["ids"][j]), task=TASKS[z["task"][j]],
                                        td_pair=[float(z[b+"td"][t, j]) for b in (k, r)],
                                        newton_pair=[int(z[b+"count"][t, j].sum()) for b in (k, r)]))

    # Compare only where tightening from N10 to N12 preserves the event bits.
    stable = ~event("N10", REF)
    improve = event("N6", REF) & ~event(BASE, REF) & stable
    harm = ~event("N6", REF) & event(BASE, REF) & stable
    return dict(schema="rf.tolerance.v1", mode=a.mode, checkpoint_seed=8011, checkpoint_update=512,
                versions=dict(mujoco=mj.__version__, torch=str(torch.__version__), numpy=np.__version__),
                sha256=dict(xml=fixture.fx.XML_SHA, initial=fixture.fx.TRAJECTORY_SHA, checkpoint=sha(fixture.ck),
                            script=sha(Path(__file__)), fixture=sha(Path(fixture.__file__)),
                            inputs=fixture.fx.digest({k: z[k] for k in ["plan", "ids", "noise", "state", "obs", "raw"]}),
                            outputs=fixture.fx.digest(z)),
                worlds=n, steps=steps, offset=a.offset, plans=z["plan"].tolist(), ids=z["ids"].tolist(),
                steps_ms=[.2, 2, 20], tolerance_and_ls=variants(), mixed_rule="N8 if (step + column) % 4 == 0 else N6",
                warnings=warnings, repeat_mismatches=repeated,
                statistics={k: stats(k) for k in arms},
                versus_N12={k: compare(k, REF) for k in arms if k not in (REF, "repeat")},
                controls={f"{k}_vs_{r}": compare(k, r) for k, r in
                          (("N6", BASE), ("N7", BASE), ("N6", "N6fix"), ("N7", "N7fix"), ("mix", BASE))},
                event_direction_N6_to_N8=dict(stable=int(stable.sum()), improve=int(improve.sum()),
                                               harm=int(harm.sum()), mixed_improve=int((improve & mask).sum()),
                                               mixed_harm=int((harm & mask).sum())),
                elapsed_cpu_replay_s=elapsed)


def main():
    global np, torch, mj, fixture
    a = parse()
    require(os.getenv("CUDA_VISIBLE_DEVICES") == "-1" and os.getenv("CODEX_HOOK") == "0",
            "CPU replay requires CUDA_VISIBLE_DEVICES=-1 CODEX_HOOK=0")
    os.environ["PROBE_POLICY"] = a.mode
    sys.path[:0] = [str(ROOT/"studies"/"adaptive"), str(ROOT/"scripts")]
    import collect as fixture
    np, torch, mj = fixture.np, fixture.torch, fixture.mj
    with torch.no_grad():
        data, warnings, elapsed = collect(a)
    row = report(data, a, warnings, elapsed)
    if a.raw:
        np.savez_compressed(a.raw, **data)
    a.out.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(a.mode, elapsed, "s", {k: v["newton"] for k, v in row["statistics"].items()}, flush=True)
    require(not warnings and not any(row["repeat_mismatches"].values()), "inspect saved replay diagnostics")
    require(not any(v["terminal"] for v in row["statistics"].values()), "terminal in fixed-length probe")


if __name__ == "__main__":
    main()
