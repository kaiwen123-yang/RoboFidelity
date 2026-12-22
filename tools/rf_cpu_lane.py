"""CPU lane for idle cores: from-scratch training, strict panels and update-noise measurements at any physics step.

MuJoCo C 4.0.0 in double precision, one process per policy, one core per process. Task code (commands, observation,
reward, contact evidence, curvature) is imported from the frozen modules. The coupled treatment only.

    export CODEX_HOOK=0 CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=1
    python -B tools/rf_cpu_lane.py build LIB_DIR
    python -B -u tools/rf_cpu_lane.py train RUN_DIR --lib LIB_DIR --seed 980001 --dt 1.0
    python -B -u tools/rf_cpu_lane.py panel OUT.json --lib LIB_DIR --weights update-000512.pt --dt 2.0 --full
    python -B -u tools/rf_cpu_lane.py stress OUT.json --lib LIB_DIR --weights update-000512.pt
    python -B -u tools/rf_cpu_lane.py cross OUT.json A.pt B.pt --lib LIB_DIR --sets 2 --steps 0.2 2 2c8
    python -B -u tools/rf_cpu_lane.py match OUT.npz --lib LIB_DIR --weights update-000256.pt

panel --full runs all 1,152 E12 commands. It is a screen, not the judge: only tools/rf_wide_eval.py decides success.
stress repeats 36 commands under heavier load, less friction and larger pushes at every step size.
cross replays the same policies on several physics settings, so that learning less is told apart from fitting one simulator.
match forks one on-policy rollout per physics setting from identical states and random draws and stores the actor
change after the 32 real Adam steps, next to the change caused by fresh action noise and by a new batch order.
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts")]
SOURCE = ROOT/"robofidelity/go2_action.c"
ROLL, EPOCHS, BATCH, LR = 32, 4, 2048, 3e-4


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(path, row):
    path = Path(path)
    tmp = path.with_name(path.name+".partial")
    tmp.write_text(json.dumps(row, allow_nan=False, sort_keys=True)+"\n", encoding="utf8")
    tmp.replace(path)


def build(folder):
    import mujoco
    base = Path(mujoco.__file__).parent
    folder.mkdir(parents=True, exist_ok=True)
    out = folder/f"go2_action-{digest(SOURCE)[:12]}.so"
    if not out.exists():
        tmp = out.with_suffix(".partial")
        lib = next(base.glob("libmujoco.so.*"))
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-fPIC", "-shared", f"-I{base/'include'}", str(SOURCE), "-o", str(tmp),
                        f"-L{base}", f"-l:{lib.name}", f"-Wl,-rpath,{base}"], check=True)
        tmp.replace(out)
    return out


def bind(lib):
    """Late imports, so that build works without PyTorch."""
    global t, np, mj, nn, Normal, fx, Evidence, Rewards, curvature, draw, command, observation, PHASE
    global LANE, FLOOR, go2_fast
    global LIB, MODEL, FEET, TRUNK, Q0, V0, SCALE, LO, HI, JL, JH, SPEC, WIDTH
    check(os.getenv("CODEX_HOOK") == "0" and os.getenv("CUDA_VISIBLE_DEVICES") == "-1" and __debug__, "dedicated CPU process")
    from studies.adaptive import collect as fx
    from torch import nn
    from torch.distributions import Normal
    from p06.support import Evidence
    from p06.train import draw, command
    from p07.objectives import Rewards, curvature
    from p03.cmd_common import observation, PHASE
    t, np, mj = fx.torch, fx.np, fx.mj
    t.set_num_threads(1)
    from robofidelity import go2_fast
    LIB, LANE = ctypes.CDLL(str(build(lib))), ctypes.CDLL(str(go2_fast.build_lane(lib)))
    MODEL, start = fx.fresh()
    FEET = np.array([MODEL.geom(k).id for k in ("FL", "FR", "RL", "RR")], np.int32)
    TRUNK, FLOOR = MODEL.body("trunk").id, MODEL.geom("floor").id
    Q0, V0 = t.tensor(start[:19]), t.tensor(start[19:])
    SCALE = t.tensor([.18, .32, .4]*4)
    LO, HI = t.tensor(MODEL.actuator_ctrlrange.T, dtype=t.float32)
    JL, JH = t.tensor(MODEL.jnt_range[MODEL.actuator_trnid[:, 0]].T, dtype=t.float32)
    SPEC = int(mj.mjtState.mjSTATE_INTEGRATION)
    WIDTH = mj.mj_stateSize(MODEL, SPEC)


def physics(dt, tolerance=1e-8, integrator="euler", friction=1., engine=False, iterations=None, soft_ms=None):
    """(model, steps per 2 ms, constants of the dedicated step or None). The dedicated step covers the Euler integrator.

    iterations caps Newton, soft_ms is the time constant of the feet and floor contacts (authored: 2 ms). Both exist to do harm on purpose."""
    m = copy.copy(MODEL)
    sub = round(2/dt)
    check(abs(sub*dt-2) < 1e-9, "the 2 ms reading must be a multiple of the step")
    m.opt.timestep, m.opt.tolerance = dt/1000., tolerance
    m.opt.integrator = getattr(mj.mjtIntegrator, "mjINT_"+integrator.upper())
    m.geom_friction[:, 0] *= friction
    if iterations:
        m.opt.iterations, engine = iterations, True
    if soft_ms:
        stiff = m.geom_solref[:, 0] == .002
        check(stiff.sum() == 5, "the floor and four feet carry the authored contact stiffness")
        m.geom_solref[stiff, 0], engine = soft_ms/1000., True
    return m, sub, None if engine or integrator != "euler" else go2_fast.constants(m)


class Plant:
    def __init__(self, n):
        self.n = n
        self.ds = [mj.MjData(MODEL) for _ in range(n)]
        self.at = (ctypes.c_void_p*n)(*[d._address for d in self.ds])
        self.xy, self.pos = np.zeros((10, n, 2), np.float32), np.zeros((10, n, 2), np.float32)
        self.fz = np.zeros((10, n, 4), np.float32)
        self.q, self.v, self.count = np.zeros((n, 19)), np.zeros((n, 18)), np.zeros(4, np.int64)
        self.general = np.zeros(n, np.uint8)                # worlds that need the full engine at the moment
        self.reset(range(n))

    def reset(self, ids):
        for i in ids:
            d = self.ds[i]
            mj.mj_resetData(MODEL, d)
            d.qpos[:], d.qvel[:] = Q0.numpy(), V0.numpy()
            self.q[i], self.v[i] = d.qpos, d.qvel
            self.general[i] = 0

    def state(self):
        s = np.empty((self.n, WIDTH))
        for i, d in enumerate(self.ds):
            mj.mj_getState(MODEL, d, s[i], SPEC)
        return s

    def load(self, s):
        for i, d in enumerate(self.ds):
            mj.mj_resetData(MODEL, d)
            mj.mj_setState(MODEL, d, s[i], SPEC)
            self.q[i], self.v[i] = d.qpos, d.qvel
            self.general[i] = 0                             # re-tested in the first 2 ms segment

    def act(self, how, ctrl, down, live=None):
        m, sub, fast = how
        live = np.ones(self.n, np.uint8) if live is None else live.astype(np.uint8)
        c, w = np.ascontiguousarray(ctrl, np.float64), np.ascontiguousarray(down, np.float64)
        p = lambda a, k: a.ctypes.data_as(ctypes.POINTER(k))
        args = (ctypes.c_void_p(m._address), self.at, p(live, ctypes.c_ubyte), self.n, p(c, ctypes.c_double), p(w, ctypes.c_double),
                TRUNK, p(FEET, ctypes.c_int), sub, p(self.xy, ctypes.c_float), p(self.pos, ctypes.c_float), p(self.fz, ctypes.c_float),
                p(self.q, ctypes.c_double), p(self.v, ctypes.c_double), p(self.count, ctypes.c_long))
        if fast is None:
            code=LIB.go2_action(*args)
            if code:
                w,j=divmod(code-1,10*sub)
                raise FloatingPointError(f"MuJoCo instability, world {w}, substep {j}, dt {m.opt.timestep}")
        else:
            LANE.go2_lane(*args, p(fast[0], ctypes.c_double), p(fast[1], ctypes.c_int), len(fast[1]), FLOOR, p(self.general, ctypes.c_ubyte))
        return t.tensor(self.q, dtype=t.float32), t.tensor(self.v, dtype=t.float32)

    def warnings(self):
        return sum(int(w.number) for d in self.ds for w in d.warning)


# ---------------------------------------------------------------- learner and task, scripts/p07/gait.py coupled
def net(out):
    a = nn.Sequential(nn.Linear(45, 128), nn.ELU(), nn.Linear(128, 128), nn.ELU(), nn.Linear(128, out))
    nn.init.orthogonal_(a[-1].weight, gain=.01 if out == 12 else 1.)
    nn.init.zeros_(a[-1].bias)
    return a


class Learner:
    def __init__(self, seed=None, ck=None):
        if seed is not None:
            t.manual_seed(seed)
        self.actor, self.critic = net(12), net(1)
        self.logstd = nn.Parameter(t.full((12,), -.9))
        self.aux = nn.Sequential(nn.Linear(140, 96), nn.ELU(), nn.Linear(96, 6))
        self.params = [*self.actor.parameters(), *self.critic.parameters(), self.logstd, *self.aux.parameters()]
        self.opt = t.optim.Adam(self.params, lr=LR, eps=1e-5)
        if ck is not None:
            for name in ("actor", "critic", "aux"):
                getattr(self, name).load_state_dict(ck[name])
            with t.no_grad():
                self.logstd.copy_(ck["logstd"])
            state = copy.deepcopy(ck["optimizer"])
            state["param_groups"][0].update(foreach=None, fused=None, capturable=False)
            self.opt.load_state_dict(state)

    def dist(self, x):
        return Normal(self.actor(x), self.logstd.exp(), validate_args=False)

    def keep(self):
        return ([p.detach().clone() for p in self.params], [{k: v.clone() for k, v in self.opt.state[p].items()} for p in self.params])

    def back(self, s):
        with t.no_grad():
            for p, a, st in zip(self.params, *s):
                p.copy_(a)
                for k, v in st.items():
                    self.opt.state[p][k].copy_(v)

    def vector(self):
        return t.nn.utils.parameters_to_vector(self.actor.parameters()).detach().clone()


class Task:
    STATE = ("serial", "plan", "clock", "horizon", "phase", "heading", "gyro", "last", "q", "v", "ref", "prev")

    def __init__(self, n, seed, plant=None):
        self.n, self.seed, self.p = n, seed, plant or Plant(n)
        self.p.reset(range(n))
        self.index = t.arange(n)
        self.serial = t.zeros(n, dtype=t.long)
        self.plan = draw(self.index, self.serial, seed)
        self.clock = t.zeros(n, dtype=t.long)
        self.horizon, self.phase = self.plan[:, 8].long().clone(), self.plan[:, 7].clone()
        self.heading, self.gyro, self.last = t.zeros(n), t.zeros(n), t.zeros(n, 12)
        self.q, self.v = t.tensor(self.p.q, dtype=t.float32), t.tensor(self.p.v, dtype=t.float32)
        self.ref, self.prev = self.q[:, :2].clone(), self.v[:, 3:6].clone()
        self.hist, self.shape = Evidence(n, "cpu"), Rewards(n, "cpu")

    def snapshot(self):
        s = {k: getattr(self, k).clone() for k in self.STATE}
        return dict(s, phys=t.from_numpy(self.p.state()), hist=self.hist.hist.clone(), sign=self.hist.last.clone(), held=self.shape.held.clone())

    def restore(self, s):
        for k in self.STATE:
            setattr(self, k, s[k].clone())
        self.p.load(s["phys"].numpy())
        self.hist.hist.copy_(s["hist"])
        self.hist.last.copy_(s["sign"])
        self.shape.held.copy_(s["held"])

    def observe(self, cmd):
        return observation(self.q[:, 7:]-Q0[7:], self.v[:, 6:], .5*(self.v[:, 3:6]+self.prev), self.gyro, self.last, cmd, self.phase, "track")

    def restart(self, done):
        self.p.reset(t.where(done)[0].tolist())
        self.hist.reset(done)
        self.shape.reset(done)
        self.q[done], self.v[done] = Q0, V0
        self.serial[done] += 1
        self.plan[done] = draw(self.index[done], self.serial[done], self.seed)
        self.phase[done], self.horizon[done], self.clock[done] = self.plan[done, 7], 600, 0
        self.heading[done], self.gyro[done], self.ref[done], self.last[done] = 0., 0., Q0[:2], 0.
        self.prev[done] = self.v[done, 3:6]

    def rollout(self, net_, noise, how, record=True):
        rows = []
        with t.no_grad():
            for z in noise:
                cmd = command(self.plan, self.clock)
                x = self.observe(cmd)
                mu = net_.actor(x)
                raw = mu+z*net_.logstd.exp()
                a = raw.tanh()
                self.prev = self.v[:, 3:6].clone()
                goal = Q0[7:]+SCALE*a
                goal[:, ::3] += self.plan[:, 6, None]
                q, v = self.p.act(how, goal.clamp(LO, HI).double().numpy(), self.plan[:, 5].double().numpy())
                self.q, self.v = q, v
                check(bool(t.isfinite(q).all() and t.isfinite(v).all()), "non-finite world")
                up = 1.-2*(q[:, 4].square()+q[:, 5].square())
                fall, bad = (q[:, 2] < .12) | (up < .36), ((q[:, 7:] < JL) | (q[:, 7:] > JH)).any(1)
                term = fall | bad
                speed, omega, _ = cmd.unbind(1)
                stopped = speed == 0
                self.heading = self.heading+.02*omega
                self.gyro = self.gyro+.02*(v[:, 5]-omega)
                c, s = self.heading.cos(), self.heading.sin()
                self.ref = self.ref+.02*t.stack((speed*c, speed*s), 1)
                forward, lateral = c*v[:, 0]+s*v[:, 1], -s*v[:, 0]+c*v[:, 1]
                gap = q[:, :2]-self.ref
                cross = -s*gap[:, 0]+c*gap[:, 1]
                w, xq, yq, zq = q[:, 3:7].unbind(1)
                yaw = t.atan2(2*(w*zq+xq*yq), 1.-2*(yq*yq+zq*zq))
                err = (forward-speed).abs()
                r = (1.8*t.exp(-24*err.square())+.60*up+.52*t.exp(-6.*(v[:, 5]-omega).square())
                     - .55*(1.-t.exp(-42*lateral.square()))-.30*(1.-t.exp(-10*cross.square()))
                     - .35*(1.-t.exp(-8*(yaw-self.heading).square()))-.25*lateral.square()
                     - .02*v[:, 3:5].square().sum(1)-20*(q[:, 2]-.29).square()
                     - .008*(self.last-a).square().sum(1)-.0003*v[:, 6:].square().sum(1)-5.*term.float())
                label, _, swap, _ = self.hist.read(t.from_numpy(self.p.fz.copy()), ~stopped)
                bonus, locked = self.shape.compute(stopped, t.from_numpy(self.p.xy.copy()), swap, term)
                r = r+bonus
                self.last, self.phase, self.clock = a.clone(), self.phase+PHASE, self.clock+1
                done = term | (self.clock >= self.horizon)
                boot = net_.critic(self.observe(command(self.plan, self.clock))).flatten()
                if record:
                    lp = Normal(mu, net_.logstd.exp(), validate_args=False).log_prob(raw).sum(1)
                    rows.append((x, raw, lp, net_.critic(x).flatten(), r, term, done, boot, label, swap, locked.float(), fall, bad, err))
                if done.any():
                    self.restart(done)
        return rows


NAMES = ("x", "a", "lp", "old", "r", "term", "done", "boot", "label", "swap", "lock", "fall", "bad", "err")


def batch(rows):
    adv, back = t.zeros_like(rows[0][4]), []
    for _, _, _, old, r, term, done, boot, *_ in reversed(rows):
        adv = r+.99*boot*(~term)-old+.99*.95*adv*(~done)
        back.append(adv+old)
    b = dict(zip(NAMES, (t.cat(z) for z in zip(*rows))))
    b["value"] = t.cat(back[::-1])
    adv = b["value"]-b["old"]
    b["adv"] = (adv-adv.mean())/(adv.std()+1e-8)
    return b


def update(net_, b, orders, worlds):
    x, a, lp, adv, value, label, done = (b[k] for k in ("x", "a", "lp", "adv", "value", "label", "done"))
    for order in orders:
        for ids in order.split(len(x)//8):
            obs = x[ids]
            pol = net_.dist(obs)
            ratio = (pol.log_prob(a[ids]).sum(1)-lp[ids]).exp()
            loss = -t.minimum(ratio*adv[ids], ratio.clamp(.8, 1.2)*adv[ids]).mean()
            loss = loss+.5*(net_.critic(obs).flatten()-value[ids]).square().mean()-.002*pol.entropy().sum(1).mean()
            loss = loss+.30*(net_.aux(t.cat([net_.actor[:-1](obs), a[ids].tanh()], 1))-label[ids]).square().mean()
            loss = loss+.25*curvature(net_.actor, x, ids, done, worlds, SCALE)
            net_.opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net_.params, 1., error_if_nonfinite=True)
            net_.opt.step()


def orders(gen, size):
    return [t.randperm(size, generator=gen) for _ in range(EPOCHS)]


# ---------------------------------------------------------------- modes
def train(a):
    out = a.out/str(a.seed)
    n = a.worlds
    arm = f"cpu-{a.integrator}-dt{a.dt:g}"+("-engine" if a.engine else "")
    meta = dict(schema="rf.cpu.v1", arm=arm, seed=a.seed, dt_ms=a.dt, integrator=a.integrator, tolerance=a.tolerance, worlds=n,
                updates=a.updates, mujoco=mj.__version__, program=digest(__file__), helper=digest(SOURCE))
    L, T = Learner(seed=a.seed), Task(n, a.seed)
    h = hashlib.sha256()
    for p in L.params:
        h.update(p.detach().numpy().tobytes())
    meta["initial_sha256"] = h.hexdigest()
    meta["schedule_sha256"] = hashlib.sha256(T.plan.numpy().tobytes()).hexdigest()
    gen, first, spent = t.Generator().manual_seed(a.seed+7), 1, 0.
    if (out/"start.json").exists():
        check(json.loads((out/"start.json").read_text()) == meta, "another experiment owns this folder")
        if (out/"complete.json").exists():
            return
        if (out/"resume.pt").exists():
            z = t.load(out/"resume.pt", weights_only=True)
            L = Learner(ck=z)
            T.restore(z["task"])
            gen.set_state(z["gen"])
            first, spent = z["update"]+1, z["spent"]
            rows = [r for r in (out/"progress.jsonl").read_text().splitlines() if json.loads(r)["update"] < first]
            (out/"progress.jsonl").write_text("".join(r+"\n" for r in rows))
        else:
            (out/"progress.jsonl").unlink(missing_ok=True)
    else:
        out.mkdir(parents=True)
        save(out/"start.json", meta)
    how = physics(a.dt, a.tolerance, a.integrator, engine=a.engine)
    begin = time.time()
    proto = dict(project="RoboFidelity-wide-v1", P08_treatment="coupled", method=arm, updates=a.updates, dt_ms=a.dt, integrator=a.integrator,
                 tolerance=a.tolerance, training_worlds=n, feedback_ms=2, decision_ms=20, backend="mujoco-c")

    def pack(u):
        return dict(actor=L.actor.state_dict(), critic=L.critic.state_dict(), aux=L.aux.state_dict(), logstd=L.logstd.detach(),
                    optimizer=L.opt.state_dict(), seed=a.seed, arm="keep_avg", treatment="coupled", update=u, protocol=proto,
                    initial_sha256=meta["initial_sha256"], schedule_sha256=meta["schedule_sha256"])

    def store(name, data):
        t.save(data, out/(name+".partial"))
        (out/(name+".partial")).replace(out/name)
    with (out/"progress.jsonl").open("a", encoding="utf8", newline="\n") as log:
        for u in range(first, a.updates+1):
            t0 = time.time()
            b = batch(T.rollout(L, t.randn(ROLL, n, 12, generator=gen), how))
            t1 = time.time()
            update(L, b, orders(gen, n*ROLL), n)
            row = dict(update=u, reward=float(b["r"].mean()), falls=int(b["fall"].sum()), joint_limits=int(b["bad"].sum()),
                       exchanges=int(b["swap"].sum()), locked=int(b["lock"].sum()), speed_mae=float(b["err"].mean()),
                       std=float(L.logstd.detach().exp().mean()), physics_s=t1-t0, learn_s=time.time()-t1, warnings=T.p.warnings())
            if u >= a.first_save and u % a.save_every == 0 or u == a.updates:
                store(f"update-{u:06d}.pt", pack(u))
                row["checkpoint"] = digest(out/f"update-{u:06d}.pt")
            log.write(json.dumps(row, allow_nan=False)+"\n")
            log.flush()
            if u % 16 == 0:
                store("resume.pt", dict(pack(u), task=T.snapshot(), gen=gen.get_state(), spent=spent+time.time()-begin))
                print(arm, a.seed, u, round(row["reward"], 3), round(row["physics_s"]+row["learn_s"], 2), "s", flush=True)
    save(out/"complete.json", dict(meta, seconds=spent+time.time()-begin, log=digest(out/"progress.jsonl"), final=digest(out/f"update-{a.updates:06d}.pt")))
    (out/"resume.pt").unlink(missing_ok=True)


def drive(actor, ids, x, how):
    """Deterministic actor on the given commands. Returns the strict score and the plant."""
    from robofidelity import strict
    n = len(ids)
    P = Plant(n)
    q, v = Q0.repeat(n, 1), V0.repeat(n, 1)
    v[:, 1] += t.tensor(x["vy0"], dtype=t.float32)
    for i, d in enumerate(P.ds):
        d.qvel[:] = v[i].numpy()
        P.v[i] = d.qvel
    q0 = q[:, :2].double().numpy()
    cmd = t.tensor(np.stack([x["request"], x["omega"], x["cue"]], -1), dtype=t.float32)
    phase, prev, gyro, last = t.tensor(x["phases"], dtype=t.float32), v[:, 3:6].clone(), t.zeros(n), t.zeros(n, 12)
    bias = t.tensor(x["bias"], dtype=t.float32)
    xy, pos, fz = (np.zeros((6000, n, k), "f4") for k in (2, 2, 4))
    first, why = np.full(n, 600, int), np.zeros(n, int)
    with t.no_grad():
        for j in range(600):
            obs = observation(q[:, 7:]-Q0[7:], v[:, 6:], .5*(v[:, 3:6]+prev), gyro, last, cmd[j], phase, "track")
            act = actor(obs).tanh()
            prev = v[:, 3:6].clone()
            goal = Q0[7:]+act*SCALE
            goal[:, ::3] += bias[j, :, None]
            live = first == 600
            nq, nv = P.act(how, goal.clamp(LO, HI).double().numpy(), x["down_N"][j].astype(float), live)
            keep = t.tensor(live)
            q[keep], v[keep] = nq[keep], nv[keep]
            for dst, src in ((xy, P.xy), (pos, P.pos), (fz, P.fz)):
                dst[10*j:10*j+10][:, live] = src[:, live]
            up = 1-2*(q[:, 4].square()+q[:, 5].square())
            fail = (((q[:, 2] < .12) | (up < .36)).long()+2*((q[:, 7:] < JL) | (q[:, 7:] > JH)).any(1).long()).numpy()
            check(bool(t.isfinite(q).all() and t.isfinite(v).all()), "non-finite world")
            hit = live & (fail > 0)
            why[hit], first[hit] = fail[hit], j
            last, phase, gyro = act, phase+PHASE, gyro+.02*(v[:, 5]-cmd[j, :, 1])
            if (first < 600).all():
                break
    return strict.score(ids, x, xy, pos, fz, first, why, q0), P


def read_actor(path):
    ck = t.load(path, map_location="cpu", weights_only=True)
    actor = net(12)
    actor.load_state_dict(ck["actor"])
    return ck, actor


def panel(a):
    from robofidelity import strict
    check(not a.out.exists(), "new output")
    ck, actor = read_actor(a.weights)
    ids, x = strict.commands(a.full)
    begin = time.time()
    out, P = drive(actor, ids, x, physics(a.dt, a.tolerance, a.integrator, engine=a.engine))
    save(a.out, dict(out, schema="rf.cpu.panel.v1", engine=a.engine, segments=P.count[2:].tolist(), seed=ck["seed"], update=ck["update"], method=ck["protocol"].get("method"), dt_ms=a.dt,
         integrator=a.integrator, weights=digest(a.weights), full=a.full, warnings=P.warnings(), seconds=time.time()-begin,
         program=digest(__file__), scope="CPU screen at a chosen step; the frozen GPU judge decides"))
    print(ck["seed"], ck["update"], a.dt, out["strict"], out["out_of"], out["fall"], "pass" if out["passes_rule"] else "-", flush=True)


# Harder contact. Thresholds stay, so these scores only compare steps with each other under one disturbance.
STRESS = {"plain": {}, "load": dict(load=6.), "slip": dict(friction=.4), "push": dict(push=12.), "all": dict(load=4., friction=.5, push=8.)}
STEPS = ((.2, "euler"), (.4, "euler"), (1., "euler"), (2., "euler"), (2., "discrete"))


def stress(a):
    from robofidelity import strict
    ck, actor = read_actor(a.weights)
    ids, plain = strict.commands(False)
    out = json.loads(a.out.read_text())["rows"] if a.out.exists() else {}
    for cond, z in STRESS.items():
        x = dict(plain, down_N=plain["down_N"]*z.get("load", 1.), vy0=plain["vy0"]*z.get("push", 1.))
        for dt, integ in STEPS:
            key = f"{cond}-{integ[0]}{round(10*dt):02d}"
            if key in out:
                continue
            how = physics(dt, 1e-8, integ, z.get("friction", 1.), engine=True)
            r, P = drive(actor, ids, x, how)
            out[key] = dict({k: r[k] for k in ("strict", "out_of", "fall", "joint_limit", "worlds", "mask", "first")}, warnings=P.warnings())
            print(ck["seed"], key, r["strict"], r["fall"], flush=True)
            save(a.out, dict(schema="rf.cpu.stress.v1", seed=ck["seed"], update=ck["update"], weights=digest(a.weights), rows=out,
                             complete=len(out) == len(STRESS)*len(STEPS), program=digest(__file__)))


KINDS = {"": "euler", "d": "discrete", "i": "implicitfast"}


def setting(spec):
    """'0.2', '2d' or '2c8' as arguments of physics(): the step in ms, d discrete or i implicitfast, cN Newton capped at N."""
    step, kind, cap = re.fullmatch(r"([0-9.]+)([di]?)(?:c([0-9]+))?", spec).groups()
    return dict(dt=float(step), integrator=KINDS[kind], iterations=int(cap) if cap else None)


def cross(a):
    """The same policies judged on several physics settings, written like 0.2, 2d or 2c8, see setting(). A policy that
    only does well on the step it was trained on has adapted to its simulator; one that stays behind on every step learned less."""
    from robofidelity import strict
    ids, x = strict.commands(False, a.sets)
    out = json.loads(a.out.read_text())["rows"] if a.out.exists() else {}
    for f in a.files:
        ck, actor = read_actor(f)
        w = digest(f)
        for spec in a.steps:
            key = f"{w[:16]}-{spec}"
            if key in out:
                continue
            t0 = time.time()
            r, P = drive(actor, ids, x, physics(engine=a.engine, **setting(spec)))
            out[key] = dict({k: r[k] for k in ("strict", "out_of", "fall", "joint_limit", "worlds", "mask", "first")}, file=Path(f).name, weights=w, seed=ck["seed"],
                            update=ck["update"], trained_ms=ck["protocol"].get("dt_ms"), judged=spec, warnings=P.warnings(), seconds=round(time.time()-t0, 1))
            print(Path(f).name, spec, r["strict"], r["out_of"], r["fall"], out[key]["seconds"], "s", flush=True)
            save(a.out, dict(schema="rf.cpu.cross.v1", sets=a.sets, rows=out, complete=len(out) == len(a.files)*len(a.steps),
                             program=digest(__file__), scope="step comparison on part of the E12 commands; the frozen GPU judge decides"))
    check(a.out.exists(), "nothing was judged")


# What one update is measured under. The caps on Newton iterations and the soft contact are there to do harm on purpose: a rule that
# calls everything harmless can detect nothing. One iteration at 2 ms is left out, the simulation blows up.
CAPS = (4, 6, 8, 10, 12)
VARIANTS = dict(H=dict(dt=.2), F=dict(dt=.1), L=dict(dt=.4), M=dict(dt=.5), S1=dict(dt=1.), S2=dict(dt=2.), D2=dict(dt=2., integrator="discrete"),
                N6=dict(dt=.2, tolerance=1e-6), **{f"I{k}": dict(dt=2., iterations=k) for k in CAPS}, K20=dict(dt=2., soft_ms=20.), S1soft=dict(dt=1., soft_ms=4.))


def match(a):
    check(not a.out.exists(), "new output")
    ck = t.load(a.weights, map_location="cpu", weights_only=True)
    L = Learner(ck=ck)
    w0, a0, n = L.keep(), L.vector(), a.worlds
    P = Plant(n)
    fine = physics(.2,engine=True)
    vectors, info = {}, []
    for k in range(a.blocks):
        # Each matched block has its own commands, warmup, sampling stream and permutations.
        gen = t.Generator().manual_seed(ck["seed"]*100000+100*ck["update"]+k)
        P.reset(range(n))
        T = Task(n, ck["seed"]+77+1009*k, P)
        T.clock = (600*t.rand(n, generator=gen)).long()
        T.horizon = t.full((n,), 600)
        T.phase = T.plan[:, 7]+PHASE*T.clock
        T.rollout(L, t.randn(a.warmup, n, 12, generator=gen), fine, record=False)
        start, after = T.snapshot(), None
        zA, zB = t.randn(ROLL, n, 12, generator=gen), t.randn(ROLL, n, 12, generator=gen)
        o1, o2 = orders(gen, n*ROLL), orders(gen, n*ROLL)
        base = probe = ref = None

        def one(name, how, noise, order, s):
            nonlocal base, probe, ref, after
            T.restore(s)
            t0 = time.time()
            b = batch(T.rollout(L, noise, how))
            if base is None:
                base, probe, after = b, b["x"][::4].clone(), T.snapshot()
            L.back(w0)
            update(L, b, order, n)
            vectors[f"{name}-{k}"] = (L.vector()-a0).numpy()
            with t.no_grad():
                now = L.actor(probe), L.logstd.detach().clone()
            L.back(w0)
            ref = ref or now
            kl = (now[1]-ref[1]+((2*ref[1]).exp()+(ref[0]-now[0]).square())/(2*(2*now[1]).exp())-.5).sum(1).mean()
            info.append(dict(block=k, name=name, kl=float(kl), seconds=time.time()-t0, reward=float(b["r"].mean()), falls=int(b["fall"].sum()),
                             exchanges=int(b["swap"].sum()), exchange_changed=int((b["swap"] != base["swap"]).sum()),
                             adv_change=float((b["adv"]-base["adv"]).norm()/base["adv"].norm()), obs_rms=float((b["x"]-base["x"]).square().mean().sqrt())))
            print(json.dumps(info[-1]), flush=True)
        one("H", fine, zA, o1, start)
        for name, spec in VARIANTS.items():
            if name != "H" and (not a.only or name in a.only):
                try:
                    one(name, physics(**spec,engine=True), zA, o1, start)
                except FloatingPointError as exc:
                    info.append(dict(block=k,name=name,invalid=str(exc)))
                    print(json.dumps(info[-1]),flush=True)
                    L.back(w0)
        if a.only:
            T.restore(after)
            continue
        shaken = dict(start, phys=start["phys"].clone())
        shaken["phys"][:, 20:38] += 1e-7*t.randn((n, 18), generator=t.Generator().manual_seed(k), dtype=t.float64)
        one("rounding", fine, zA, o1, shaken)
        one("order", fine, zA, o2, start)
        one("noise", fine, zB, o1, start)
        T.restore(after)
    tmp = a.out.with_name(a.out.name+".partial.npz")
    np.savez_compressed(tmp, info=json.dumps(info), start=a0.numpy(), seed=ck["seed"], update=ck["update"], weights=digest(a.weights),
                        worlds=n, program=digest(__file__), **vectors)
    tmp.replace(a.out)


def summary(files, out):
    """Cross-block products of the policy change. Two different blocks share no random draw, so their inner product
    estimates the square of the expected change without the noise that a single block carries."""
    import numpy as np
    table = {}
    for f in files:
        with np.load(f, allow_pickle=False) as z:
            v = {}
            for k in z.files:
                name, _, i = k.rpartition("-")
                if name:
                    v.setdefault(name, {})[int(i)] = z[k].astype(float)
            seed, update = int(z["seed"]), int(z["update"])
        ids = sorted(v["H"])
        pair = lambda x, y: float(np.mean([x[i]@y[j] for i in ids for j in ids if i != j]))
        size = lambda x: float(np.mean([x[i]@x[i] for i in ids]))
        hh = pair(v["H"], v["H"])
        for name, x in v.items():
            if set(x)!=set(ids):continue
            if name == "H":
                continue
            d = {i: x[i]-v["H"][i] for i in ids}
            ll = pair(x, x)
            table.setdefault(name, []).append(dict(seed=seed, update=update, blocks=len(ids), hh=hh, hl=(pair(v["H"], x)+pair(x, v["H"]))/2, ll=ll,
                             vh=size(v["H"])-hh, vl=size(x)-ll, bias2=pair(d, d), paired2=size(d)))
    save(out, dict(schema="rf.cpu.match.v2", rows=table, files={Path(f).name: digest(f) for f in files}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("build", "train", "panel", "stress", "cross", "match", "summary"))
    p.add_argument("out", type=Path)
    p.add_argument("files", nargs="*", type=Path, help="match outputs for summary, checkpoints for cross")
    p.add_argument("--lib", type=Path)
    p.add_argument("--weights", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--dt", type=float, default=.2)
    p.add_argument("--tolerance", type=float, default=1e-8)
    p.add_argument("--integrator", choices=("euler", "implicitfast", "discrete"), default="euler")
    p.add_argument("--updates", type=int, default=512)
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--first-save", type=int, default=256)
    p.add_argument("--full", action="store_true")
    p.add_argument("--sets", type=int, default=2, choices=(1, 2, 3, 4), help="cross: 36 commands each")
    p.add_argument("--steps", nargs="+", default=["0.2"], help="cross: physics settings such as 0.2, 2d (discrete) or 2c8 (Newton capped at 8)")
    p.add_argument("--engine", action="store_true", help="mj_step everywhere, without the dedicated feet-on-plane step")
    p.add_argument("--only", nargs="*", help="match: these variants and H, without the three noise branches")
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--warmup", type=int, default=128)
    a = p.parse_args()
    if a.mode == "build":
        from robofidelity import go2_fast
        lib, _ = build(a.out), go2_fast.build_lane(a.out)
        save(a.out/"built.json", dict(library=lib.name, sha256=digest(lib), source=digest(SOURCE)))
        print(lib)
    elif a.mode == "summary":
        summary(a.files, a.out)
    else:
        bind(a.lib)
        dict(train=train, panel=panel, stress=stress, cross=cross, match=match)[a.mode](a)
