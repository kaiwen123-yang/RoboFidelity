"""Wide multi-policy PPO on the official MJWarp path. Frozen Go2 task, configurable training physics.

One process, one physics batch, S policy slots of 512 worlds. Every slot owns its weights, Adam moments and
step count, random stream, schedule, episode clocks, advantage statistics and mini-batch order. Networks of
all slots run as batched matrix products, so 32 policies cost about as many launches as one. Physics step,
Newton tolerance, integrator and determinism flag are training variables. They never touch the judge:
exported checkpoints are scored by the frozen E12 evaluator at 0.2 ms on MJWarp 4.0.0 (tools/rf_wide_eval.py).

A finished slot can take the next seed at an update barrier (dynamic pool). Slot count, and therefore every
array shape, stays fixed, which is the condition under which partner independence is tested by --audit.

Needs MuJoCo and MJWarp 4.2.0, Warp 1.20.0, PyTorch and the verified assets/go2 bundle.
    CODEX_HOOK=0 WARP_CACHE_PATH=... python -B -u tools/rf_wide.py train NEW_DIR --arm dt1 --dt 1.0 \
        --slots 32 --seeds 970001-970032 --updates 512
    python -B -u tools/rf_wide.py screen OUT_DIR --runs RUN_DIR --dt 2.0 --slots 8 [--follow]
--device cpu runs the same program on Warp's CPU backend with a small --worlds, for tests only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"tools"), str(ROOT/"scripts")]
import numpy as np
import torch as t
from torch.nn import functional as F

SCHEMA = "rf.wide.v1"
ROLL, EPOCHS, BATCHES = 32, 4, 8
LR, EPS, B1, B2 = 3e-4, 1e-5, .9, .999
GAMMA, LAMBDA = .99, .95
OBS, ACT = 45, 12
NAMES = ("actor", "critic", "aux")
SHAPES = dict(actor=((OBS, 128), (128, 128), (128, ACT)), critic=((OBS, 128), (128, 128), (128, 1)),
              aux=((128+ACT, 96), (96, 6)))


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(path, row):
    path = Path(path)
    tmp = path.with_name(path.name+".partial")
    with tmp.open("w", encoding="utf8", newline="\n") as f:
        json.dump(row, f, allow_nan=False, sort_keys=True, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


# ---------------------------------------------------------------- schedules, vectorised over per-world seeds
def draw(index, serial, seed):
    """p06.train.draw with one seed per world. Counter based, so a schedule never depends on its neighbours."""
    pair = index//2
    x = (serial*512+pair)[:, None]*17+t.arange(12, device=index.device)[None]+seed[:, None]*8191
    x = (x ^ (x >> 16))*0x45d9f3b & 0xffffffff
    x = (x ^ (x >> 16))*0x45d9f3b & 0xffffffff
    u = ((x ^ (x >> 16)) & 0xffffff).float()/(1 << 24)
    sign = 1.-2.*(index % 2).float()
    side = sign*(1.-2.*(u[:, 0] < .5).float())
    speed, speed2 = .12+.13*u[:, 1], .12+.13*u[:, 2]
    turn = side*(.12+.2*u[:, 3])
    stop = (150+110*u[:, 4]).long()
    restart = stop+25+(61*u[:, 5]).long()
    mode = (3*u[:, 6]).long()
    down = (mode == 1).float()*(2+4*u[:, 7])
    bias = (mode == 2).float()*sign*(.004+.006*u[:, 8])*(1.-2.*(u[:, 9] < .5).float())
    phase = math.pi*(2*u[:, 10]+(sign < 0).float())
    first = (300+300*u[:, 11]).long()
    plan = t.stack((speed, speed2, turn, stop, restart, down, bias, phase, first), 1)
    j = ((index//2+1)*2654435761+(serial+1)*1664525+seed*1013904223) & 0xffffffff
    j = ((j ^ (j >> 16))*2246822519) & 0xffffffff
    delay = ((j >> 8) % 31).float()
    plan[:, 5] *= 1.6666666
    plan[:, 6] *= 1.5
    return t.cat([plan, delay[:, None]], 1)


# ---------------------------------------------------------------- one weight set per slot, batched products
class Bank:
    """Stacked actor, critic, auxiliary head and log std for S slots, plus a per-slot Adam."""
    def __init__(self, slots, device):
        self.s, self.device = slots, device
        self.p, self.kind = [], []
        for name in NAMES:
            for i, (a, b) in enumerate(SHAPES[name]):
                for part, shape in (("weight", (b, a)), ("bias", (b,))):
                    self.kind.append((name, f"{2*i}.{part}"))
                    self.p.append(t.zeros((slots, *shape), device=device))
            if name == "critic":
                self.kind.append(("logstd", ""))
                self.p.append(t.zeros((slots, ACT), device=device))
        for x in self.p:
            x.requires_grad_(True)
        self.m = [t.zeros_like(x) for x in self.p]
        self.v = [t.zeros_like(x) for x in self.p]
        self.step = t.zeros(slots, dtype=t.float64, device=device)
        self.ls = self.kind.index(("logstd", ""))
        self.at = {name: [i for i, k in enumerate(self.kind) if k[0] == name] for name in NAMES}

    def layers(self, name):
        ix = self.at[name]
        return [(self.p[a], self.p[b]) for a, b in zip(ix[::2], ix[1::2])]

    def run(self, name, x, depth=None):
        """x is (slots, batch, features). depth stops after that many hidden layers and returns the features."""
        rows = self.layers(name)
        for i, (w, b) in enumerate(rows):
            x = t.baddbmm(b[:, None], x, w.mT)
            if i < len(rows)-1:
                x = F.elu(x)
            if depth == i+1:
                return x
        return x

    def std(self):
        return self.p[self.ls].exp()

    def assign(self, slot, seed):
        """Same draws, order and gains as the frozen learner: actor, critic, auxiliary head on the global stream."""
        from torch import nn
        t.manual_seed(seed)
        if self.device.type == "cuda":
            t.cuda.manual_seed_all(seed)

        def make(name):
            a = []
            for i, (n, m) in enumerate(SHAPES[name]):
                a += [nn.Linear(n, m), nn.ELU()]
            net = nn.Sequential(*a[:-1]).to(self.device)
            if name != "aux":
                nn.init.orthogonal_(net[-1].weight, gain=.01 if name == "actor" else 1.)
                nn.init.zeros_(net[-1].bias)
            return dict(net.named_parameters())
        nets = {name: make(name) for name in NAMES}
        h = hashlib.sha256()
        with t.no_grad():
            for (name, key), x, m, v in zip(self.kind, self.p, self.m, self.v):
                x[slot] = -.9 if name == "logstd" else nets[name][key]
                m[slot] = 0.
                v[slot] = 0.
                h.update(x[slot].cpu().numpy().tobytes())
            self.step[slot] = 0.
        gen = t.Generator(device=self.device)
        gen.set_state(t.cuda.get_rng_state() if self.device.type == "cuda" else t.get_rng_state())
        return gen, h.hexdigest()

    def adam(self, grads):
        """Clip each slot to unit norm on its own, then torch.optim.Adam's formula with a per-slot step count."""
        sq = sum(g.reshape(self.s, -1).square().sum(1) for g in grads)
        norm = sq.sqrt()
        check(bool(t.isfinite(norm).all()), "non-finite gradient")
        scale = (1./(norm+1e-6)).clamp(max=1.)
        self.step += 1
        c1 = (1.-B1**self.step)
        c2 = (1.-B2**self.step)
        with t.no_grad():
            for x, g, m, v in zip(self.p, grads, self.m, self.v):
                view = (self.s,)+(1,)*(x.ndim-1)
                g = g*scale.view(view)
                m.lerp_(g, 1.-B1)
                v.mul_(B2).addcmul_(g, g, value=1.-B2)
                den = v.sqrt().div_(c2.sqrt().to(x.dtype).view(view)).add_(EPS)
                x.sub_((LR/c1).to(x.dtype).view(view)*m/den)
        return norm

    def export(self, slot):
        out = {name: {k[1]: self.p[i][slot].detach().cpu().clone() for i, k in enumerate(self.kind) if k[0] == name}
               for name in NAMES}
        # The frozen learner registers actor, critic, logstd, aux in this order, which is also self.kind's order.
        state = {i: dict(step=t.tensor(float(self.step[slot])), exp_avg=self.m[i][slot].cpu().clone(),
                         exp_avg_sq=self.v[i][slot].cpu().clone()) for i in range(len(self.p))}
        group = dict(lr=LR, betas=(B1, B2), eps=EPS, weight_decay=0, amsgrad=False, maximize=False, foreach=None,
                     capturable=False, differentiable=False, fused=None, params=list(range(len(self.p))))
        return dict(out, logstd=self.p[self.ls][slot].detach().cpu().clone(),
                    optimizer=dict(state=state, param_groups=[group]))


# ---------------------------------------------------------------- physics
class Plant:
    """MJWarp worlds advanced by one captured graph per 20 ms action, with 2 ms force and velocity readings."""
    def __init__(self, n, a, device):
        import warp as wp
        import mujoco as mj
        import mujoco_warp as mw
        from mujoco_warp._src import solver, support
        from p08 import v3_solver_test as fx
        version=getattr(a,"stack","4.2.0")
        check((mj.__version__,mw.__version__,wp.__version__)==(version,version,"1.20.0"),"engine version")
        wp.config.log_level = wp.LOG_WARNING
        if os.getenv("WARP_CACHE_PATH"):
            wp.config.kernel_cache_dir = os.environ["WARP_CACHE_PATH"]
        wp.init()
        self.cuda = device.type == "cuda"
        wp.set_device("cuda:0" if self.cuda else "cpu")
        if self.cuda:
            t.cuda.set_stream(wp.stream_to_torch(wp.get_stream()))
        base = Path(os.environ.get("RF_FIXTURE_ROOT", ROOT/"assets/go2"))
        native, _ = fx.fixture_data(base, mj)
        with np.load(base/fx.TRAJECTORY, allow_pickle=False) as f:
            start = f["control"][0, 1:38].astype("f4")
        sub = round(2/a.dt)
        check(abs(sub*a.dt-2) < 1e-9, "the 2 ms reading must be a multiple of the step")
        native.opt.integrator = dict(euler=mj.mjtIntegrator.mjINT_EULER, implicitfast=mj.mjtIntegrator.mjINT_IMPLICITFAST,
                                     discrete=mj.mjtIntegrator.mjINT_DISCRETE)[a.integrator]
        native.opt.timestep = a.dt/1000.
        # Two ways to do harm on purpose, for the control arms of the ladder. Off everywhere else, the screen and the judge included.
        if getattr(a, "iterations", 0):
            native.opt.iterations = a.iterations
        if getattr(a, "soft_ms", 0):
            stiff = native.geom_solref[:, 0] == .002
            check(stiff.sum() == 5, "the floor and four feet carry the authored contact stiffness")
            native.geom_solref[stiff, 0] = a.soft_ms/1000.
        m = mw.put_model(native)
        m.opt.tolerance.fill_(a.tolerance)
        m.opt.deterministic = getattr(mw.DeterminismType, a.determinism.upper())
        d = mw.make_data(native, nworld=n, nconmax=a.nconmax, njmax=160)
        self.fast = bool(version=="4.2.0" and self.cuda and solver._megakernel_supported(m) and solver._megakernel_onchip(m, d))
        check(self.fast or not self.cuda or a.integrator != "euler" or a.allow_slow, "official single-kernel solve not taken")
        feet = wp.array([native.geom(k).id for k in ("FL", "FR", "RL", "RR")], dtype=int)
        ids = wp.array(np.arange(d.naconmax, dtype=np.int32), dtype=int)
        six = wp.zeros(d.naconmax, dtype=wp.spatial_vector)
        trace, xy, pos = wp.zeros((10, n, 4), dtype=float), wp.zeros((10, n, 2), dtype=float), wp.zeros((10, n, 2), dtype=float)

        @wp.kernel(module="unique", enable_backward=False)
        def load(tick: int, count: wp.array(dtype=int), geom: wp.array(dtype=wp.vec2i), world: wp.array(dtype=int),
                 foot: wp.array(dtype=int), force: wp.array(dtype=wp.spatial_vector), out: wp.array3d(dtype=float)):
            j = wp.tid()
            if j >= count[0]:
                return
            for k in range(4):
                if geom[j][1] == foot[k]:
                    wp.atomic_add(out, tick, world[j], k, force[j][2])
                if geom[j][0] == foot[k]:
                    wp.atomic_add(out, tick, world[j], k, -force[j][2])

        @wp.kernel(module="unique", enable_backward=False)
        def base_speed(tick: int, vel: wp.array2d(dtype=float), at: wp.array2d(dtype=float), out: wp.array3d(dtype=float),
                       where: wp.array3d(dtype=float)):
            w = wp.tid()
            for k in range(2):
                out[tick, w, k] = vel[w, k]
                where[tick, w, k] = at[w, k]

        def body():
            trace.zero_()
            for h in range(10):
                for _ in range(sub):
                    mw.step(m, d)
                support.contact_force(m, d, ids, True, six)
                wp.launch(load, dim=d.naconmax, inputs=[h, d.nacon, d.contact.geom, d.contact.worldid, feet, six, trace])
                wp.launch(base_speed, dim=n, inputs=[h, d.qvel, d.qpos, xy, pos])
        self.n, self.wp, self.mw, self.model, self.data, self.sub = n, wp, mw, m, d, sub
        self.q, self.v, self.u, self.wrench, over, self.warm, self.time = [wp.to_torch(x) for x in (
            d.qpos, d.qvel, d.ctrl, d.xfrc_applied, d.overflow, d.qacc_warmstart, d.time)]
        self.over = over.reshape(-1)
        self.trace, self.xy, self.pos = wp.to_torch(trace), wp.to_torch(xy), wp.to_torch(pos)
        self.keep = (feet, ids, six, trace, xy, pos)
        self.trunk = native.body("trunk").id
        ten = lambda z: t.as_tensor(np.asarray(z), dtype=t.float32, device=device)
        self.q0, self.v0 = ten(start[:19]), ten(start[19:])
        self.neutral = self.q0[7:]
        self.lo, self.hi = ten(native.actuator_ctrlrange.T)
        self.jlo, self.jhi = ten(native.jnt_range[native.actuator_trnid[:, 0]].T)
        self.scale = ten([.18, .32, .4]*4)
        self.mask_wp = wp.zeros(n, dtype=wp.bool)
        self.mask = wp.to_torch(self.mask_wp)
        self.reset(t.ones(n, dtype=t.bool, device=device))
        self.body = body
        if self.cuda:
            for _ in range(2):
                mw.step(m, d)
            wp.synchronize()
            with wp.ScopedCapture() as cap:
                body()
            self.graph = cap.graph
        self.reset(t.ones(n, dtype=t.bool, device=device))

    def reset(self, done):
        self.mask.copy_(done)
        self.mw.reset_data(self.model, self.data, self.mask_wp)
        self.q[done] = self.q0
        self.v[done] = self.v0
        self.wrench[done] = 0.

    def step(self, action, bias, down):
        goal = self.neutral+self.scale*action
        goal[:, ::3] += bias[:, None]
        self.u.copy_(goal.clamp(self.lo, self.hi))
        self.wrench[:, self.trunk, 2] = -down
        self.over.zero_()
        self.wp.capture_launch(self.graph) if self.cuda else self.body()

    def carry(self):
        return dict(q=self.q, v=self.v, u=self.u, wrench=self.wrench, warm=self.warm, time=self.time)


# ---------------------------------------------------------------- task state and learner
class Pool:
    STATE = ("serial", "plan", "clock", "horizon", "phase", "heading", "gyro", "last", "ref", "prev")

    def __init__(self, a, out):
        from p06.support import Evidence
        from p07.objectives import Rewards
        from p03.cmd_common import observation, PHASE
        from p06.train import command
        self.a, self.out = a, Path(out)
        self.device = t.device(a.device)
        self.s, self.w = a.slots, a.worlds
        self.n = self.s*self.w
        self.observation, self.command, self.PHASE = observation, command, PHASE
        self.sim = Plant(self.n, a, self.device)
        self.bank = Bank(self.s, self.device)
        self.hist, self.shape = Evidence(self.n, self.device), Rewards(self.n, self.device)
        z = lambda *k, **kw: t.zeros((self.n, *k), device=self.device, **kw)
        self.index = t.arange(self.w, device=self.device).repeat(self.s)
        self.seed = z(dtype=t.long)
        self.serial, self.clock, self.horizon = z(dtype=t.long), z(dtype=t.long), z(dtype=t.long)
        self.plan, self.phase, self.heading, self.gyro = z(10), z(), z(), z()
        self.last, self.ref, self.prev = z(ACT), z(2), z(3)
        self.slot = [None]*self.s
        self.line = list(a.seeds)
        self.gen = [None]*self.s
        self.spent = dict(rollout=0., update=0., save=0., other=0.)
        self.finished = {}
        self.boot_obs = self.prior = None

    # -- slots
    def fill(self, i):
        """Give slot i the next seed. Worlds restart from the shared pose; nothing of the previous owner survives."""
        seed = self.line.pop(0)
        self.gen[i], init = self.bank.assign(i, seed)
        mine = t.zeros(self.n, dtype=t.bool, device=self.device)
        mine[i*self.w:(i+1)*self.w] = True
        self.seed[mine] = seed
        self.serial[mine] = -1
        self.restart(mine)
        self.horizon[mine] = self.plan[mine, 8].long()
        folder = self.out/str(seed)
        folder.mkdir(parents=True)
        plan = self.plan[mine].cpu().numpy()
        self.slot[i] = dict(seed=seed, update=0, folder=folder, init=init, totals={}, idle=False,
                            schedule=hashlib.sha256(plan.tobytes()).hexdigest())
        save(folder/"start.json", dict(schema=SCHEMA, seed=seed, slot=i, initial_sha256=init, arm=self.a.arm,
             schedule_sha256=self.slot[i]["schedule"], dt_ms=self.a.dt, tolerance=self.a.tolerance, integrator=self.a.integrator,
             determinism=self.a.determinism, iterations=self.a.iterations, soft_ms=self.a.soft_ms, worlds=self.w, at=time.time()))

    def restart(self, done):
        self.sim.reset(done)
        self.hist.reset(done)
        self.shape.reset(done)
        self.serial[done] += 1
        self.plan[done] = draw(self.index[done], self.serial[done], self.seed[done])
        self.phase[done] = self.plan[done, 7]
        self.horizon[done] = 600
        self.clock[done] = 0
        self.heading[done] = 0.
        self.gyro[done] = 0.
        self.ref[done] = self.sim.q0[:2]
        self.last[done] = 0.
        self.prev[done] = self.sim.v0[3:6]

    def observe(self, cmd):
        s = self.sim
        return self.observation(s.q[:, 7:]-s.neutral, s.v[:, 6:], .5*(s.v[:, 3:6]+self.prev), self.gyro, self.last,
                                cmd, self.phase, "track")

    def lanes(self, x):
        return x.view(self.s, self.w, *x.shape[1:])

    # -- one PPO rollout, same arithmetic as scripts/p07/gait.py for the coupled treatment
    @t.no_grad()
    def rollout(self):
        a, s = self.a, self.sim
        noise = t.stack([t.randn((ROLL, self.w, ACT), device=self.device, generator=g) for g in self.gen], 1)
        std = self.bank.std()
        keep = []
        for j in range(ROLL):
            cmd = self.command(self.plan, self.clock)
            x = self.observe(cmd)
            if j == 0 and self.boot_obs is not None:
                check(t.equal(self.boot_obs[~self.prior], x[~self.prior]), "observation changed across the update")
            wide = self.lanes(x)
            mu = self.bank.run("actor", wide)
            raw = mu+noise[j]*std[:, None]
            act = raw.tanh().reshape(self.n, ACT)
            self.prev.copy_(s.v[:, 3:6])
            s.step(act, self.plan[:, 6], self.plan[:, 5])
            q, v = s.q, s.v
            up = 1.-2*(q[:, 4].square()+q[:, 5].square())
            fall = (q[:, 2] < .12) | (up < .36)
            bad = ((q[:, 7:] < s.jlo) | (q[:, 7:] > s.jhi)).any(1)
            sick = ~t.isfinite(q).all(1) | ~t.isfinite(v).all(1) | ~t.isfinite(s.trace).all(0).all(1) | ~t.isfinite(s.xy).all(0).all(1)
            term = fall | bad
            speed, omega, _ = cmd.unbind(1)
            stopped = speed == 0
            self.heading.add_(.02*omega)
            self.gyro.add_(.02*(v[:, 5]-omega))
            c, z = self.heading.cos(), self.heading.sin()
            self.ref += .02*t.stack((speed*c, speed*z), 1)
            forward, lateral = c*v[:, 0]+z*v[:, 1], -z*v[:, 0]+c*v[:, 1]
            delta = q[:, :2]-self.ref
            cross = -z*delta[:, 0]+c*delta[:, 1]
            w, xq, yq, zq = q[:, 3:7].unbind(1)
            yaw = t.atan2(2*(w*zq+xq*yq), 1.-2*(yq*yq+zq*zq))
            err = (forward-speed).abs()
            r = (1.8*t.exp(-24*err.square())+.60*up+.52*t.exp(-6.*(v[:, 5]-omega).square())
                 - .55*(1.-t.exp(-42*lateral.square()))-.30*(1.-t.exp(-10*cross.square()))
                 - .35*(1.-t.exp(-8*(yaw-self.heading).square()))-.25*lateral.square()
                 - .02*v[:, 3:5].square().sum(1)-20*(q[:, 2]-.29).square()
                 - .008*(self.last-act).square().sum(1)-.0003*v[:, 6:].square().sum(1)-5.*term.float())
            label, _, swap, _ = self.hist.read(s.trace, ~stopped)
            bonus, locked = self.shape.compute(stopped, s.xy, swap, term)
            r = r+bonus
            self.last.copy_(act)
            self.phase.add_(self.PHASE)
            self.clock.add_(1)
            done = term | (self.clock >= self.horizon)
            after = self.observe(self.command(self.plan, self.clock))
            boot = self.bank.run("critic", self.lanes(after)).reshape(-1)
            lp = -(noise[j].square()/2+self.bank.p[self.bank.ls][:, None]+.5*math.log(2*math.pi)).sum(2)
            keep.append((wide.clone(), raw, lp, self.bank.run("critic", wide).squeeze(2), *[self.lanes(k.clone()) for k in (
                r, term, done, boot, label, swap, locked, fall, bad, err, s.over != 0, stopped)]))
            ill, some = t.stack([sick.any(), done.any()]).tolist()
            check(not ill, f"non-finite world at action {j}")
            if some:
                self.restart(done)
            if j == ROLL-1:
                self.boot_obs, self.prior = after, done
        return [t.stack(k, 1) for k in zip(*keep)]

    def learn(self, T):
        """T fields are (slot, action, world, ...). Nothing is averaged across slots."""
        x, raw, lp, old, r, term, done, boot, label, swap, lock, *_ = T
        with t.no_grad():
            adv = t.zeros_like(old[:, 0])
            value = t.empty_like(old)
            for j in range(ROLL-1, -1, -1):
                adv = r[:, j]+GAMMA*boot[:, j]*(~term[:, j])-old[:, j]+GAMMA*LAMBDA*adv*(~done[:, j])
                value[:, j] = adv+old[:, j]
            flat = lambda k: k.reshape(self.s, ROLL*self.w, *k.shape[3:])
            x, raw, lp, old, value, done, label = map(flat, (x, raw, lp, old, value, done, label))
            adv = value-old
            adv = (adv-adv.mean(1, keepdim=True))/(adv.std(1, keepdim=True)+1e-8)
            check(bool(t.isfinite(value).all()), "non-finite return")
        size = ROLL*self.w
        orders = t.stack([t.stack([t.randperm(size, device=self.device, generator=g) for _ in range(EPOCHS)]) for g in self.gen])
        if getattr(getattr(self,"a",None),"reverse_order",False):
            # Reverse the sampled minibatch sequence without consuming the action generator.
            orders=orders.reshape(self.s,EPOCHS,BATCHES,-1).flip(2).reshape(self.s,EPOCHS,size)
        row = t.arange(self.s, device=self.device)[:, None]
        b, w = self.bank, self.w
        act = raw.tanh()
        for e in range(EPOCHS):
            for ids in orders[:, e].split(size//BATCHES, 1):
                obs = x[row, ids]
                hidden = b.run("actor", obs, 2)
                wt, bias = b.layers("actor")[-1]
                mu = t.baddbmm(bias[:, None], hidden, wt.mT)
                ls = b.p[b.ls][:, None]
                logp = -(((raw[row, ids]-mu)*(-ls).exp()).square()/2+ls+.5*math.log(2*math.pi)).sum(2)
                ratio = (logp-lp[row, ids]).exp()
                g = adv[row, ids]
                policy = -t.minimum(ratio*g, ratio.clamp(.8, 1.2)*g).mean(1)
                critic = (b.run("critic", obs).squeeze(2)-value[row, ids]).square().mean(1)
                entropy = (b.p[b.ls]+.5+.5*math.log(2*math.pi)).sum(1)
                guess = b.run("aux", t.cat([hidden, act[row, ids]], 2))
                predict = (guess-label[row, ids]).square().mean((1, 2))
                one, two = (ids-w).clamp(min=0), (ids-2*w).clamp(min=0)
                valid = (ids >= 2*w) & ~done[row, two] & ~done[row, one]
                k0, k1, k2 = b.run("actor", t.cat([x[row, two], x[row, one], obs], 1)).tanh().chunk(3, 1)
                bend = (((k2-2*k1+k0)*self.sim.scale).square().sum(2)*valid).sum(1)/valid.sum(1).clamp(min=1)
                loss = policy+.5*critic-.002*entropy+.30*predict+.25*bend
                norm = b.adam(t.autograd.grad(loss.sum(), b.p))
        return policy.detach(), critic.detach(), norm

    # -- bookkeeping
    def checkpoint(self, i):
        lane = self.slot[i]
        u = lane["update"]
        path = lane["folder"]/f"update-{u:06d}.pt"
        data = dict(self.bank.export(i), seed=lane["seed"], arm="keep_avg", treatment="coupled", update=u,
                    initial_sha256=lane["init"], schedule_sha256=lane["schedule"], cuda_rng=self.gen[i].get_state(),
                    protocol=dict(project="RoboFidelity-wide-v1", P08_treatment="coupled", method=self.a.arm, updates=self.a.updates,
                                  dt_ms=self.a.dt, integrator=self.a.integrator, tolerance=self.a.tolerance, iterations=self.a.iterations,
                                  soft_ms=self.a.soft_ms,
                                  training_worlds=self.w, feedback_ms=2, decision_ms=20))
        tmp = path.with_suffix(".partial")
        t.save(data, tmp)
        tmp.replace(path)
        h = hashlib.sha256()
        for k, w in sorted(data["actor"].items()):
            check(bool(t.isfinite(w).all()), "non-finite weights")
            h.update(k.encode())
            h.update(w.contiguous().numpy().tobytes())
        rec=dict(name=path.name, sha256=digest(path), actor=h.hexdigest())
        if self.a.audit_state:
            # Fingerprint live state at the same private clock. Ignore storage addresses and paths.
            sl=slice(i*self.w,(i+1)*self.w)
            groups=dict(learner=[x[i] for x in self.bank.p],
                        adam=[self.bank.step[i],*[x[i] for x in self.bank.m+self.bank.v]],
                        rng=[data["cuda_rng"]], task=[getattr(self,k)[sl] for k in self.STATE],
                        history=[self.hist.hist[:,sl],self.hist.last[sl],self.shape.held[sl],self.boot_obs[sl],self.prior[sl]],
                        physics=[x[sl] for x in self.sim.carry().values()],
                        feedback=[self.sim.trace[:,sl],self.sim.xy[:,sl],self.sim.pos[:,sl]])
            def stamp(vs):
                st=hashlib.sha256()
                for v in vs:
                    st.update(str((v.dtype,list(v.shape))).encode())
                    st.update(v.detach().contiguous().cpu().numpy().tobytes())
                return st.hexdigest()
            rec["identity"]={k:stamp(v) for k,v in groups.items()}
        return rec

    def log(self, T, stats):
        r, fall, bad, err, swap, lock, over = T[4], T[11], T[12], T[13], T[9], T[10], T[14]
        cols = t.stack([r.mean((1, 2)), err.mean((1, 2)), *[k.float().sum((1, 2)) for k in (fall, bad, swap, lock, over)],
                        *[k.float() for k in stats], self.bank.std().mean(1).detach()], 1).cpu().tolist()
        names = ("reward", "speed_mae", "falls", "joint_limits", "exchanges", "locked", "warned", "actor_loss", "critic_loss",
                 "grad_norm", "std")
        return [dict(zip(names, c)) for c in cols]

    def snapshot(self):
        """Everything needed to continue bit for bit at an update barrier."""
        path = self.out/"resume.pt"
        tmp = path.with_suffix(".partial")
        t.save(dict(schema=SCHEMA, p=[x.detach().cpu() for x in self.bank.p], m=[x.cpu() for x in self.bank.m], v=[x.cpu() for x in self.bank.v],
                    step=self.bank.step.cpu(), task={k: getattr(self, k).cpu() for k in self.STATE}, seed=self.seed.cpu(),
                    hist=self.hist.hist.cpu(), sign=self.hist.last.cpu(), held=self.shape.held.cpu(),
                    phys={k: v.cpu() for k, v in self.sim.carry().items()}, gen=[g.get_state() for g in self.gen],
                    boot=self.boot_obs.cpu(), prior=self.prior.cpu(), line=self.line, spent=self.spent, finished=self.finished,
                    slot=[dict(s, folder=str(s["folder"])) for s in self.slot], tick=self.tick), tmp)
        tmp.replace(path)

    def load(self):
        z = t.load(self.out/"resume.pt", map_location="cpu", weights_only=True)
        check(z["schema"] == SCHEMA, "snapshot version")
        with t.no_grad():
            for ours, theirs in ((self.bank.p, z["p"]), (self.bank.m, z["m"]), (self.bank.v, z["v"])):
                for x, y in zip(ours, theirs, strict=True):
                    x.copy_(y)
        self.bank.step.copy_(z["step"])
        for k in self.STATE:
            getattr(self, k).copy_(z["task"][k])
        self.seed.copy_(z["seed"])
        self.hist.hist.copy_(z["hist"])
        self.hist.last.copy_(z["sign"])
        self.shape.held.copy_(z["held"])
        for k, v in self.sim.carry().items():
            v.copy_(z["phys"][k])
        for i, g in enumerate(z["gen"]):
            self.gen[i] = t.Generator(device=self.device)
            self.gen[i].set_state(g)
        self.boot_obs, self.prior = z["boot"].to(self.device), z["prior"].to(self.device)
        self.line, self.spent, self.finished, self.tick = z["line"], z["spent"], z["finished"], z["tick"]
        self.slot = [dict(s, folder=Path(s["folder"])) for s in z["slot"]]
        # Rows written after the snapshot belong to work that will be redone.
        rows = [r for r in (self.out/"blocks.jsonl").read_text().splitlines() if json.loads(r)["tick"] <= self.tick]
        (self.out/"blocks.jsonl").write_text("".join(r+"\n" for r in rows))

    def sync(self):
        if self.sim.cuda:
            t.cuda.synchronize()
        return time.perf_counter()

    def train(self):
        a = self.a
        if a.resume:
            self.load()
        else:
            self.tick = 0
            for i in range(self.s):
                self.fill(i)
        t0 = self.sync()
        fresh = 0
        with (self.out/"blocks.jsonl").open("a", encoding="utf8", newline="\n") as f:
            while True:
                b0 = self.sync()
                T = self.rollout()
                b1 = self.sync()
                stats = self.learn(T)
                b2 = self.sync()
                self.tick += 1
                fresh += 1
                rows = self.log(T, stats)
                del T
                leave = []
                for i, (lane, row) in enumerate(zip(self.slot, rows)):
                    if lane["idle"]:
                        row.update(seed=None, update=None)
                        continue
                    lane["update"] += 1
                    u = lane["update"]
                    for k in ("falls", "joint_limits", "exchanges", "warned"):
                        lane["totals"][k] = lane["totals"].get(k, 0)+row[k]
                    row.update(seed=lane["seed"], update=u)
                    end = u >= a.updates
                    if end or u >= a.first_save and u % a.save_every == 0:
                        row["checkpoint"] = self.checkpoint(i)
                    # The pool may retire a qualified seed, honoured where a checkpoint exists, or let a hopeless one go, honoured every 16 updates.
                    if end or "checkpoint" in row and (self.out/"retire"/str(lane["seed"])).exists() or \
                            u >= a.first_save and u % 16 == 0 and (self.out/"leave"/str(lane["seed"])).exists():
                        leave.append(i)
                b3 = self.sync()
                for k, dt in zip(("rollout", "update", "save"), (b1-b0, b2-b1, b3-b2)):
                    self.spent[k] += dt
                f.write(json.dumps(dict(tick=self.tick, seconds=[b1-b0, b2-b1, b3-b2], elapsed=b3-t0, lanes=rows), allow_nan=False)+"\n")
                f.flush()
                if self.tick % 8 == 0 or leave:
                    save(self.out/"live.json", dict(tick=self.tick, seconds_per_update=b3-b0, seeds=[s["seed"] for s in self.slot],
                         update=[s["update"] for s in self.slot], idle=sum(s["idle"] for s in self.slot),
                         reward=[round(r["reward"], 4) for r in rows], waiting=len(self.line), at=time.time()))
                    print(a.arm, self.tick, round(b3-b0, 3), "s", round(sum(r["reward"] for r in rows)/self.s, 3),
                          int(sum(r["falls"] for r in rows)), flush=True)
                for i in leave:
                    lane = self.slot[i]
                    self.finished[str(lane["seed"])] = dict(update=lane["update"], slot=i, totals=lane["totals"], init=lane["init"],
                                                            checkpoint=rows[i].get("checkpoint"), tick=self.tick)
                    if self.line:
                        self.fill(i)
                        # The new owner starts from the common pose, so the stored bootstrap observation is not its own.
                        self.prior = self.prior.clone()
                        self.prior[i*self.w:(i+1)*self.w] = True
                    else:
                        # Shapes stay fixed. An empty slot keeps stepping and is neither logged nor saved.
                        lane["idle"] = True
                if all(s["idle"] for s in self.slot):
                    break
                if self.tick % a.snapshot_every == 0:
                    self.snapshot()
                if a.stop_after and fresh >= a.stop_after:
                    self.snapshot()
                    return None
        return self.sync()-t0


def main(a):
    out = a.out
    check(os.getenv("CODEX_HOOK") == "0" and __debug__, "set CODEX_HOOK=0 and run without -O")
    check(a.worlds % 2 == 0 and (a.device == "cpu" or a.worlds == 512), "512 worlds per policy on the GPU")
    check(len(set(a.seeds)) == len(a.seeds) >= a.slots, "distinct seeds, at least one per slot")
    t.set_num_threads(max(1, a.threads))
    run = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items() if k not in ("resume", "stop_after", "mode")}
    pins = {f: digest(ROOT/f) for f in ("tools/rf_wide.py", "scripts/p06/support.py", "scripts/p06/train.py", "scripts/p07/objectives.py",
                                        "scripts/p07/gait.py", "scripts/p03/cmd_common.py", "scripts/p08/v3_solver_test.py")}
    if a.resume:
        old = json.loads((out/"run.json").read_text())
        check(old["arguments"] == json.loads(json.dumps(run)) and old["pins"] == pins, "resume needs the registered arguments and sources")
        check(old["versions"][:2]==[a.stack,a.stack],"wrong resume stack")
    else:
        out.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    pool = Pool(a, out)
    if not a.resume:
        import mujoco
        import mujoco_warp
        import warp
        save(out/"run.json", dict(schema=SCHEMA, arguments=run, pins=pins, substeps_per_action=10*pool.sim.sub, worlds=pool.n,
             single_kernel_solve=pool.sim.fast, device=t.cuda.get_device_name(0) if pool.sim.cuda else "cpu",
             versions=[mujoco.__version__, mujoco_warp.__version__, warp.__version__, str(t.__version__)], started=time.time(),
             scope="training only; success is decided by the frozen E12 evaluator"))
    loop = pool.train()
    if loop is None:
        print("stopped at an update barrier; continue with --resume", flush=True)
        return
    rows = [json.loads(r) for r in (out/"blocks.jsonl").read_text().splitlines()]
    tail = np.array([r["seconds"] for r in rows[2:] or rows])
    save(out/"complete.json", dict(schema=SCHEMA, run=digest(out/"run.json"), blocks=digest(out/"blocks.jsonl"), learners=pool.finished,
         updates=pool.tick, loop_s=loop, process_s=time.perf_counter()-begin, spent=pool.spent,
         median_update_s=dict(zip(("rollout", "learn", "save"), np.median(tail, 0).tolist())),
         peak_mib=t.cuda.max_memory_allocated()/2**20 if pool.sim.cuda else 0., resumed=bool(a.resume)))
    (out/"resume.pt").unlink(missing_ok=True)
    print("complete", a.arm, len(pool.finished), "policies", round(loop, 1), "s", flush=True)


def audit(a):
    """Same seeds alone, among other partners, in other slots and across a restart must give identical weights."""
    import copy
    check(a.slots >= 2 and len(a.seeds) >= 2*a.slots, "audit needs twice as many seeds as slots")
    s, seeds = a.slots, a.seeds
    target = seeds[0]
    others = seeds[1:]
    cases = dict(first=[target, *others[:s-1]], again=[target, *others[:s-1]], partners=[target, *others[s-1:2*s-2]],
                 moved=[*others[:s-1], target])
    actors, states = {}, {}
    a.audit_state=True
    for name, order in cases.items():
        b = copy.copy(a)
        b.out, b.seeds, b.resume = a.out/name, order, False
        main(b)
        cp=json.loads((b.out/"complete.json").read_text())["learners"][str(target)]["checkpoint"]
        actors[name],states[name]=cp["actor"],cp["identity"]
    b = copy.copy(a)
    b.out, b.seeds, b.resume, b.stop_after = a.out/"restart", cases["first"], False, max(1, a.updates//2)
    main(b)
    b.resume, b.stop_after = True, 0
    main(b)
    actors["restart"] = json.loads((b.out/"complete.json").read_text())["learners"][str(target)]["checkpoint"]["actor"]
    states["restart"]=json.loads((b.out/"complete.json").read_text())["learners"][str(target)]["checkpoint"]["identity"]
    verdict = {k: v == actors["first"] and states[k]==states["first"] for k,v in actors.items()}
    save(a.out/"audit.json", dict(schema="rf.wide.audit.v1", target=target, slots=s, worlds=a.worlds, updates=a.updates, dt_ms=a.dt,
         determinism=a.determinism, actors=actors, states=states, equal=verdict, passed=all(verdict.values()), device=a.device))
    print("audit", verdict, flush=True)
    check(all(verdict.values()), "a policy depended on its partners, slot or restart")


def screen(a):
    """Deterministic policies on the 1,152 E12 commands at a chosen step. A filter in front of the frozen judge, never a verdict.

    a.runs are training folders (RUN/SEED/update-XXXXXX.pt). With --follow the process stays until every folder is complete.
    """
    from robofidelity import strict
    from p03.cmd_common import observation, PHASE
    device = t.device(a.device)
    ids, x = strict.commands(a.commands == 1152)
    c, s = len(ids), a.slots
    n = s*c
    check(c == a.commands and os.getenv("CODEX_HOOK") == "0", "36 or 1152 commands, CODEX_HOOK=0")
    a.out.mkdir(parents=True, exist_ok=True)
    sim, bank = Plant(n, a, device), Bank(s, device)
    wide = lambda z: t.as_tensor(np.asarray(z), dtype=t.float32, device=device)[..., None, :].expand(*z.shape[:-1], s, c).reshape(*z.shape[:-1], n)
    speed, omega, cue, bias, down = (wide(x[k]) for k in ("request", "omega", "cue", "bias", "down_N"))
    phase0, push = wide(x["phases"]), wide(x["vy0"])
    everyone = t.ones(n, dtype=t.bool, device=device)
    host = t.empty((6000, n, 8), pin_memory=sim.cuda)
    start = np.repeat(sim.q0[:2].cpu().double().numpy()[None], c, 0)
    pins = dict(program=digest(__file__), rule=digest(strict.__file__))

    @t.no_grad()
    def rollout():
        sim.reset(everyone)
        q, v = sim.q, sim.v
        v[:, 1] += push
        prev, gyro, last, phase = v[:, 3:6].clone(), t.zeros(n, device=device), t.zeros((n, ACT), device=device), phase0.clone()
        live = everyone.clone()
        first, why = t.full((n,), 600, device=device), t.zeros(n, dtype=t.long, device=device)
        for j in range(600):
            cmd = t.stack((speed[j], omega[j], cue[j]), 1)
            obs = observation(q[:, 7:]-sim.neutral, v[:, 6:], .5*(v[:, 3:6]+prev), gyro, last, cmd, phase, "track")
            act = bank.run("actor", obs.view(s, c, OBS)).tanh().reshape(n, ACT)
            prev = v[:, 3:6].clone()
            sim.step(act, bias[j], down[j])
            up = 1.-2*(q[:, 4].square()+q[:, 5].square())
            sick = ~t.isfinite(q).all(1) | ~t.isfinite(v).all(1)
            fall = (q[:, 2] < .12) | (up < .36) | sick
            limit = ((q[:, 7:] < sim.jlo) | (q[:, 7:] > sim.jhi)).any(1)
            row = t.cat((sim.xy, sim.pos, sim.trace), 2)*live[None, :, None]
            host[10*j:10*j+10].copy_(t.nan_to_num(row), non_blocking=sim.cuda)
            hit = live & (fall | limit)
            why[hit] = (fall.long()+2*limit.long())[hit]
            first[hit] = j
            live &= ~hit
            last, phase, gyro = act, phase+PHASE, gyro+.02*(v[:, 5]-omega[j])
            if bool((hit | sick).any()):
                sim.reset(hit | sick)
        if sim.cuda:
            t.cuda.synchronize()
        return first.cpu().numpy(), why.cpu().numpy()

    while True:
        ended = all((r/"complete.json").exists() for r in a.runs)       # looked up before listing, so nothing is missed
        todo = []
        for r in a.runs:
            for f in sorted(r.glob("*/update-*.pt")):
                key = f"{int(f.parent.name)}-{int(f.stem[7:])}"
                if int(f.stem[7:]) >= a.first_save and not (a.out/(key+".json")).exists():
                    todo.append((int(f.stem[7:]), key, f))
        todo.sort()
        if not todo:
            if ended or not a.follow:
                break
            time.sleep(2)
            continue
        for k in range(0, len(todo), s):
            part = todo[k:k+s]
            t0 = time.perf_counter()
            cps = [t.load(f, map_location="cpu", weights_only=True) for _, _, f in part]
            with t.no_grad():
                for i in range(s):
                    cp = cps[min(i, len(cps)-1)]
                    for (name, key), p in zip(bank.kind, bank.p):
                        if name == "actor":
                            p[i] = cp["actor"][key].to(device)
            first, why = rollout()
            t1 = time.perf_counter()
            raw = host.numpy()
            for i, ((u, key, f), cp) in enumerate(zip(part, cps)):
                w = slice(i*c, (i+1)*c)
                out = strict.score(ids, x, raw[:, w, :2], raw[:, w, 2:4], raw[:, w, 4:], first[w], why[w], start)
                save(a.out/(key+".json"), dict(out, schema="rf.wide.screen.v1", seed=int(cp["seed"]), update=int(cp["update"]), checkpoint=digest(f),
                     method=cp["protocol"].get("method"), dt_ms=a.dt, integrator=a.integrator, tolerance=a.tolerance, batch=len(part),
                     rollout_s=t1-t0, single_kernel_solve=sim.fast, **pins))
                print("screen", key, out["strict"], out["out_of"], out["fall"], round(t1-t0, 2), "s", flush=True)


def numbers(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a)+1))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("train", "audit", "screen"))
    p.add_argument("out", type=Path)
    p.add_argument("--arm", default="dt0.2", help="label written into checkpoints and used by the evaluator")
    p.add_argument("--seeds", type=numbers, help="970001-970032 or a comma list; extra seeds wait for a free slot")
    p.add_argument("--slots", type=int, default=32)
    p.add_argument("--worlds", type=int, default=512)
    p.add_argument("--updates", type=int, default=512)
    p.add_argument("--dt", type=float, default=.2, help="physics step in ms: 0.1 0.2 0.4 0.5 1 2")
    p.add_argument("--tolerance", type=float, default=1e-8)
    p.add_argument("--integrator", choices=("euler", "implicitfast", "discrete"), default="euler")
    p.add_argument("--determinism", choices=("none", "constraint", "all"), default="constraint")
    p.add_argument("--iterations", type=int, default=0, help="cap on Newton iterations, 0 keeps the model's own; only for the control arms")
    p.add_argument("--soft-ms", type=float, default=0., help="contact time constant of floor and feet, 0 keeps the authored 2 ms; only for the control arms")
    p.add_argument("--allow-slow", action="store_true", help="accept the multi-launch solver, needed by the discrete integrator")
    p.add_argument("--nconmax", type=int, default=32)
    p.add_argument("--save-every", type=int, default=64)
    p.add_argument("--first-save", type=int, default=256)
    p.add_argument("--snapshot-every", type=int, default=64)
    p.add_argument("--stack", choices=("4.0.0","4.2.0"), default="4.2.0")
    p.add_argument("--audit-state", action="store_true")
    p.add_argument("--reverse-order", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-after", type=int, default=0, help="stop at this many updates and leave a resumable snapshot")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--runs", type=Path, nargs="*", default=[], help="screen: training folders")
    p.add_argument("--follow", action="store_true", help="screen: wait for new checkpoints until the runs are complete")
    p.add_argument("--commands", type=int, default=1152, help="screen: 1152, or 36 for tests")
    a = p.parse_args()
    if a.mode == "screen":
        check(bool(a.runs), "--runs")
        screen(a)
    else:
        check(bool(a.seeds), "--seeds")
        for k in ("runs", "follow", "commands"):
            delattr(a, k)
        audit(a) if a.mode == "audit" else main(a)
